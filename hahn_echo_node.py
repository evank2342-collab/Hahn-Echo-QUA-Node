# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from typing import List, Literal
from scipy.optimize import curve_fit

from qm.qua import *

from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate import QualibrationNode, NodeParameters
from quam_config import Quam
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher


# %% {Description}
description = """
        Hahn Echo Pulse Sequence
This sequence applies x90 - tau - x180 - tau - (-x90) - measure. It measures the Hahn-echo coherence decay and can be used to estimate T2_echo.
The closing pi/2 pulse is always on the same axis as the opening one, with the opposite sign, so the echo ends in the excited state.

Fit: P(t) = A*exp(-(t/T2)^n) + C, with t = 2*tau the total echo time.
With state discrimination the offset C is fixed at fit_offset (0.5 = fully dephased, ideal readout);
set fit_offset to (P(1|1) + P(1|0)) / 2 from your readout calibration for a more accurate value

Prerequisites:
  - Verify fidelity of state preparation starting in |0⟩
  - Tune selected qubits frequency’s via ”02a resonator spectroscopy”
  - Verify high fidelity of state discrimination and readout via ”07 iq blobs”
  - Calibrate the x90 and x180 pulse amplitudes via Qua’s ”04b power rabi”
  - After following calibrations run ”05 T1” and ”06b echo” nodes to obtain baseline T1 & T2 for comparison
"""

class Parameters(NodeParameters):                      
    qubits: List[str] | None = None
    num_shots: int = 1000              # was orginally 10_000, dont want to run over allowed runtime within group
    tau_min: int = 4                        # clock cycles (4 ns each)
    tau_max: int = 2000             # clock cycles; longest echo time = 8 * tau_max ns
    d_tau: int = 40            # clock cycles
    half_pi_operation: Literal["x90", "-x90", "y90", "-y90"] = "x90"
    pi_operation: Literal["x180", "y180"] = "x180"
    use_state_discrimination: bool = True
    fit_offset: float | None = 0.5     # fixed fit offset for state data; None = let it floatuv run 
    reset_type: Literal['thermal', 'active', 'active_gef']="thermal"
    simulate: bool = False
    simulation_duration_ns: int = 10_000  # in ns
    multiplexed: bool = True
    timeout: int = 120


node = QualibrationNode[Parameters, Quam](
    name="Hahn_Echo_QUA_Node",  # Name should be unique
    description=description,  # Describe what the node is doing, which is also reflected in the QUAlibrate GUI
    parameters=Parameters(),  # Node parameters defined under quam_experiment/experiments/node_name
    machine=Quam.load(),
)

@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Allow the user to locally set the node parameters for debugging purposes, or execution in the Python IDE."""
    pass

# %% {create_QUA_program}
@node.run_action()
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits= len(qubits)

    n_avg=node.parameters.num_shots

    ## forces minimum in clock cylcles 
    assert node.parameters.tau_min >= 4, "Minimum tau must be at least 4 clock cycles."
    assert node.parameters.tau_max >= node.parameters.tau_min
    assert node.parameters.d_tau > 0


    taus = np.arange(node.parameters.tau_min, node.parameters.tau_max + 0.1, node.parameters.d_tau, dtype=int)  # Linear sweep
    pi90=node.parameters.half_pi_operation
    pi180=node.parameters.pi_operation
    # Closing pi/2: same axis as the opening pulse, opposite sign, so the echo
    # always ends at a pole whatever half_pi_operation is set to.
    closing_pulse = {"x90": "-x90", "-x90": "x90", "y90": "-y90", "-y90": "y90"}[pi90]

    node.namespace["taus"]=taus
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "tau": xr.DataArray(
            taus,
            attrs={
                "long_name": "Free evolution time",
                "units": "clock cycles",
            },
        ),
    }

    with program() as node.namespace["qua_program"]:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        tau = declare(int)

        ##add some additional values

        if node.parameters.use_state_discrimination:
            state=[declare(int) for _ in range(num_qubits)]
            state_st=[declare_stream() for _ in range(num_qubits)]


        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()

            with for_(n, 0, n < n_avg, n + 1):
                with for_(*from_array(tau, taus)):
                    for i, qubit in multiplexed_qubits.items():
                        qubit.reset(node.parameters.reset_type, node.parameters.simulate, )

                    align()

                    for i, qubit in multiplexed_qubits.items():
                        qubit.xy.play(pi90)                       ##start pulses
                        wait(tau, qubit.xy.name)
                                                                 
                        qubit.xy.play(pi180)
                        wait(tau, qubit.xy.name)

                        qubit.xy.play(closing_pulse)                #end pulses
                
                    align()

                    for i, qubit in multiplexed_qubits.items():
                        if node.parameters.use_state_discrimination:
                            qubit.readout_state(state[i])
                            save(state[i], state_st[i])

                        else:
                            qubit.resonator.measure("readout", qua_vars=(I[i], Q[i]),)

                            save(I[i], I_st[i])
                            save(Q[i], Q_st[i])
                    align()
                save(n, n_st)    

        # Average each tau point over the outer shot loop. The numbered stream
        # names (I1, I2, state1, ...) are the names used by the analysis below.
        with stream_processing():
            n_st.save("n")
            for i, qubit in enumerate(qubits):
                if node.parameters.use_state_discrimination:
                    state_st[i].buffer(len(taus)).average().save(f"state{i + 1}")
                else:
                    I_st[i].buffer(len(taus)).average().save(f"I{i + 1}")
                    Q_st[i].buffer(len(taus)).average().save(f"Q{i + 1}")



# %% {simulate}
@node.run_action(skip_if=not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program"""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Simulate the QUA program, generate the waveform report and plot the simulated samples
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    # Store the figure, waveform report and simulated samples
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}

# %% {Execute}
@node.run_action(skip_if=node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP, execute the QUA program and fetch the raw data and store it in a xarray dataset called "ds_raw"."""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Execute the QUA program only if the quantum machine is available (this is to avoid interrupting running jobs).
    dataset = None
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        # The job is stored in the node namespace to be reused in the fetching_data run_action
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        # Display the progress bar
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher.get("n", 0),
                node.parameters.num_shots,
                start_time=data_fetcher.t_start,
            )
        # Display the execution report to expose possible runtime errors
        node.log(job.execution_report())
    if dataset is None:
        raise RuntimeError("No data was fetched from the job; check the execution report above.")
    # Register the raw dataset
    node.results["ds_raw"] = dataset

# %% {Analyse_data}
def _stretched(t, A, T, nexp, C):
    return A * np.exp(-(t / T) ** nexp) + C


def _fit(t, y, free_exponent, offset=None):
    """Fit y = A*exp(-(t/T)^n) + C.

    offset: a number fixes C (0.5 = fully dephased echo in state mode);
            None lets C float. With a free offset and a window much shorter than
            T2, A, T and C trade off against each other and T runs to its bound,
            which is why the offset is fixed for state data.
    free_exponent: False fixes n = 1 (simple exponential).
    """
    C0 = float(y[-1]) if offset is None else float(offset)
    A0 = float(y[0] - C0)
    T0 = max(float(t[-1]), 1.0)

    # Always fit A and T; optionally n and C.
    names, p0, lo, hi = ["A", "T"], [A0, T0], [-np.inf, 1.0], [np.inf, 1e7]
    if free_exponent:
        names.append("n"); p0.append(1.0); lo.append(0.5); hi.append(4.0)
    if offset is None:
        names.append("C"); p0.append(C0); lo.append(-np.inf); hi.append(np.inf)

    def model(t, *p):
        d = dict(zip(names, p))
        return _stretched(t, d["A"], d["T"], d.get("n", 1.0), d.get("C", C0))

    popt, pcov = curve_fit(model, t, y, p0=p0, bounds=(lo, hi), maxfev=20000)
    perr = np.sqrt(np.diag(pcov))
    fitted = model(t, *popt)
    rss = float(np.sum((y - fitted) ** 2))
    n_pts, k = len(t), len(popt)
    params = {name: (float(v), float(e)) for name, v, e in zip(names, popt, perr)}
    T2, T2_err = params["T"]
    return dict(
        params=params,
        aic=n_pts * np.log(rss / n_pts + 1e-300) + 2 * k,
        resid_std=float(np.std(y - fitted)),
        # Rule of thumb: flag fits with a large relative error, and, with a free
        # offset, fits whose T2 lies far beyond the measured window.
        reliable=bool(np.isfinite(T2_err) and T2_err < 0.3 * T2
                      and (offset is not None or T2 < 3 * t[-1])),
        model=fitted,
    )


def _get_qubit_trace(ds, base_name, qubit_index, qubit_name):
    """Get one qubit's trace from the individually named QUA result streams."""
    indexed_name = f"{base_name}{qubit_index + 1}"
    if indexed_name in ds.data_vars:
        data = ds[indexed_name]
    elif base_name in ds.data_vars:
        
        data = ds[base_name]
    else:
        available = list(ds.data_vars)
        raise KeyError(
            f"Could not find result variable '{indexed_name}' (or '{base_name}'). "
            f"Available dataset variables: {available}"
        )

    if "qubit" in data.dims:
        data = data.sel(qubit=qubit_name)
    return np.asarray(data.values, dtype=float).squeeze()


@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Fit the Hahn-echo decay for each qubit and store T2_echo results."""
    ds = node.results["ds_raw"]
    if "tau" not in ds.coords and "tau" not in ds:
        raise KeyError(
            "The fetched dataset has no 'tau' coordinate. "
            f"Available coordinates: {list(ds.coords)}; variables: {list(ds.data_vars)}"
        )

    tau_cycles = np.asarray(ds["tau"].values, dtype=float).squeeze()
    # tau is one free-evolution interval in 4 ns clock cycles; echo time is 2*tau.
    t = 8.0 * tau_cycles
    node.namespace["echo_time_ns"] = t

    var = "state" if node.parameters.use_state_discrimination else "I"
    # A fixed offset only makes sense for state data (0..1); raw I always floats.
    offset = node.parameters.fit_offset if node.parameters.use_state_discrimination else None
    node.namespace["fit_offset_used"] = offset
    fit_results, models = {}, {}
    for i, q in enumerate(node.namespace["qubits"]):
        y = _get_qubit_trace(ds, var, i, q.name)
        if y.size != t.size:
            raise ValueError(
                f"{q.name}: received {y.size} data points but the tau sweep has {t.size} points. "
                f"Dataset variables: {list(ds.data_vars)}"
            )

        res = {"success": False}
        try:
            simple = _fit(t, y, False, offset)
            stretched = _fit(t, y, True, offset)
            res.update(
                success=True,
                reliable=simple["reliable"],
                T2_echo_ns=simple["params"]["T"][0],
                T2_echo_err_ns=simple["params"]["T"][1],
                contrast=float(abs(simple["params"]["A"][0])),
                offset=(offset if offset is not None else simple["params"]["C"][0]),
                offset_fixed=offset is not None,
                resid_std=simple["resid_std"],
                T2_stretched_ns=stretched["params"]["T"][0],
                T2_stretched_err_ns=stretched["params"]["T"][1],
                decay_exponent=stretched["params"]["n"][0],
                decay_exponent_err=stretched["params"]["n"][1],
                stretch_justified=bool(simple["aic"] - stretched["aic"] > 10),
            )
            if not simple["reliable"]:
                node.log(
                    f"{q.name}: T2_echo fit is poorly constrained "
                    f"({res['T2_echo_ns']/1e3:.1f} ± {res['T2_echo_err_ns']/1e3:.1f} us). "
                    "Extend tau_max, add shots, or fix the offset."
                )
            models[q.name] = (simple["model"], stretched["model"])
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            res["error"] = str(exc)

        fit_results[q.name] = res

    node.results["fit_results"] = fit_results
    node.namespace["models"] = models
    for name, result in fit_results.items():
        node.log(f"{name}: {result}")
    node.outcomes = {
        name: ("successful" if result["success"] and result["reliable"] else "failed")
        for name, result in fit_results.items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the measured Hahn-echo traces and their fitted decay curves."""
    ds = node.results["ds_raw"]
    var = "state" if node.parameters.use_state_discrimination else "I"
    t = node.namespace["echo_time_ns"]
    qubits = node.namespace["qubits"]

    ncols = 3
    nrows = int(np.ceil(len(qubits) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False
    )
    for ax in axes.flat[len(qubits):]:
        ax.axis("off")

    for i, (ax, q) in enumerate(zip(axes.flat, qubits)):
        y = _get_qubit_trace(ds, var, i, q.name)
        t_us = t / 1e3
        ax.plot(t_us, y, ".", label="Measured")
        result = node.results["fit_results"][q.name]
        if result["success"]:
            simple, stretched = node.namespace["models"][q.name]
            flag = "" if result["reliable"] else " (unreliable)"
            ax.plot(t_us, simple, "r-",
                    label=f"T2_echo = {result['T2_echo_ns']/1e3:.1f} ± "
                          f"{result['T2_echo_err_ns']/1e3:.1f} µs{flag}")
            ax.plot(t_us, stretched, "g--",
                    label=f"stretched, n = {result['decay_exponent']:.2f} ± "
                          f"{result['decay_exponent_err']:.2f}")
            ax.legend(fontsize=8)
        ax.set_title(q.name)
        ax.set_xlabel("Echo time 2τ [µs]")
        ax.set_ylabel("State" if node.parameters.use_state_discrimination else "Readout I")

    offset = node.namespace.get("fit_offset_used")
    fig.suptitle("Hahn echo" + ("" if offset is None else f" (offset fixed at {offset})"))
    fig.tight_layout()
    plt.show()
    node.results["figures"] = {"echo": fig}


@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

