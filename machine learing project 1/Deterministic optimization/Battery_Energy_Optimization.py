
# ============================================================
# BATTERY ENERGY SCHEDULING AND OPTIMIZATION
# ============================================================
# Model 1: Load and Generation (LG)
# Model 2: Battery Storage (S)
# Model 3: Load, Generation and Storage (LGS)
#
# Optimization tools: Pyomo, HiGHS and CVXPY
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyomo.environ as pyo
import cvxpy as cp
from pathlib import Path


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

T = 24
dt_h = 1.0

time = range(T)

# Battery specifications
E_max_kwh = 13.5

P_ch_max_kw = 5.0
P_dis_max_kw = 5.0

eta_ch = 0.96
eta_dis = 0.96

SoC0_kwh = 6.0
SoC_terminal = 6.0

# Battery degradation parameters
beta = 1.5
kappa_cyc = 1.0


# ============================================================
# 2. INPUT DATA
# ============================================================

# Building electricity demand in kW
load = np.array([
    1.4, 1.4, 1.3, 1.2, 1.1, 1.0,
    0.6, 0.6, 0.7, 0.8, 1.0, 1.2,
    1.3, 1.4, 1.5, 1.4, 1.2, 1.0,
    1.1, 1.3, 1.6, 1.8, 1.8, 1.6
])

# Solar PV generation in kW
pv = np.array([
    0.0, 0.0, 0.0, 1.0, 2.0, 3.0,
    0.2, 0.5, 1.0, 2.0, 3.2, 3.8,
    4.0, 4.2, 3.6, 2.8, 1.8, 0.8,
    2.2, 1.1, 0.6, 0.0, 0.0, 0.0
])

# Electricity purchase price in EUR/kWh
import_price = np.array([
    0.16, 0.15, 0.14, 0.14, 0.15, 0.17,
    0.18, 0.17, 0.16, 0.16, 0.15, 0.15,
    0.16, 0.18, 0.20, 0.22, 0.24, 0.26,
    0.30, 0.34, 0.38, 0.40, 0.38, 0.34
])

# Electricity selling price in EUR/kWh
export_price = np.array([
    0.10, 0.10, 0.10, 0.10, 0.10, 0.10,
    0.10, 0.10, 0.10, 0.10, 0.10, 0.10,
    0.14, 0.16, 0.18, 0.20, 0.22, 0.24,
    0.29, 0.30, 0.30, 0.40, 0.30, 0.30
])


# ============================================================
# 3. INPUT DATA VALIDATION
# ============================================================

if not (
    len(load) == len(pv)
    == len(import_price)
    == len(export_price)
    == T
):
    raise ValueError("Input data must contain 24 time steps.")

if not 0 < eta_ch <= 1 or not 0 < eta_dis <= 1:
    raise ValueError("Battery efficiency must be between 0 and 1.")

if not 0 <= SoC0_kwh <= E_max_kwh:
    raise ValueError("Invalid initial battery energy.")

if not 0 <= SoC_terminal <= E_max_kwh:
    raise ValueError("Invalid terminal battery energy.")

if np.any(export_price > import_price):
    raise ValueError(
        "Export prices exceed import prices. "
        "Additional grid trading constraints are required."
    )


# ============================================================
# 4. CREATE INPUT DATAFRAME
# ============================================================

input_data = pd.DataFrame({
    "Hour": list(time),
    "Load_kW": load,
    "PV_kW": pv,
    "Import_Price_EUR_kWh": import_price,
    "Export_Price_EUR_kWh": export_price
})

input_data["Net_Demand_kW"] = load - pv

print("\n========== INPUT DATA ==========")
print(input_data.to_string(index=False))


# ============================================================
# 5. MODEL 1: LOAD AND GENERATION (LG)
# ============================================================
# This model does not include a battery.
# Grid import and export are calculated directly from
# the difference between building demand and PV generation.


def build_lg(load, pv, import_price, export_price, dt_h):

    net_demand = load - pv

    # Import electricity when demand exceeds PV generation
    grid_import = np.maximum(net_demand, 0)

    # Export electricity when PV exceeds demand
    grid_export = np.maximum(-net_demand, 0)

    # Calculate hourly electricity cost and revenue
    import_cost = grid_import * import_price * dt_h

    export_revenue = grid_export * export_price * dt_h

    hourly_profit = export_revenue - import_cost

    total_profit = np.sum(hourly_profit)

    results = pd.DataFrame({
        "Hour": np.arange(len(load)),
        "Load_kW": load,
        "PV_kW": pv,
        "Net_Demand_kW": net_demand,
        "Grid_Import_kW": grid_import,
        "Grid_Export_kW": grid_export,
        "Import_Cost_EUR": import_cost,
        "Export_Revenue_EUR": export_revenue,
        "Profit_EUR": hourly_profit
    })

    return results, total_profit


# ============================================================
# 6. MODEL 2: BATTERY STORAGE (S)
# ============================================================
# This model contains only the battery and the grid.
# The objective is to maximize electricity arbitrage profit.
# Optimization method: Linear Programming (LP)


def build_s():

    # Create an empty Pyomo model
    model = pyo.ConcreteModel()

    # Define the optimization time horizon
    model.time = pyo.RangeSet(0, T - 1)

    # --------------------------------------------------------
    # Decision variables
    # --------------------------------------------------------

    model.x_ch = pyo.Var(
        model.time,
        domain=pyo.NonNegativeReals,
        bounds=(0, P_ch_max_kw)
    )

    model.x_dis = pyo.Var(
        model.time,
        domain=pyo.NonNegativeReals,
        bounds=(0, P_dis_max_kw)
    )

    model.SoC = pyo.Var(
        model.time,
        domain=pyo.NonNegativeReals,
        bounds=(0, E_max_kwh)
    )

    # --------------------------------------------------------
    # Battery state-of-charge constraint
    # --------------------------------------------------------

    def soc_balance_rule(m, t):

        charging_energy = (
            eta_ch * m.x_ch[t] * dt_h
        )

        discharging_energy = (
            m.x_dis[t] * dt_h / eta_dis
        )

        if t == 0:

            return (
                m.SoC[t]
                == SoC0_kwh
                + charging_energy
                - discharging_energy
            )

        return (
            m.SoC[t]
            == m.SoC[t - 1]
            + charging_energy
            - discharging_energy
        )

    model.soc_balance = pyo.Constraint(
        model.time,
        rule=soc_balance_rule
    )

    # --------------------------------------------------------
    # Terminal battery energy constraint
    # --------------------------------------------------------

    model.terminal_soc = pyo.Constraint(
        expr=model.SoC[T - 1] >= SoC_terminal
    )

    # --------------------------------------------------------
    # Objective function
    # --------------------------------------------------------

    model.profit = pyo.Objective(

        expr=sum(

            (
                export_price[t] * model.x_dis[t]
                - import_price[t] * model.x_ch[t]
            ) * dt_h

            for t in model.time
        ),

        sense=pyo.maximize
    )

    # --------------------------------------------------------
    # Select and run the HiGHS solver
    # --------------------------------------------------------

    solver = pyo.SolverFactory("appsi_highs")

    if not solver.available(exception_flag=False):
        raise RuntimeError("HiGHS solver is not available.")

    solver_results = solver.solve(
        model,
        tee=False,
        load_solutions=False
    )

    termination = solver_results.solver.termination_condition

    if termination != pyo.TerminationCondition.optimal:
        raise RuntimeError(
            f"Storage optimization failed: {termination}"
        )

    model.solutions.load_from(solver_results)

    # --------------------------------------------------------
    # Extract the optimization results
    # --------------------------------------------------------

    charge = np.array([
        pyo.value(model.x_ch[t])
        for t in model.time
    ])

    discharge = np.array([
        pyo.value(model.x_dis[t])
        for t in model.time
    ])

    soc = np.array([
        pyo.value(model.SoC[t])
        for t in model.time
    ])

    import_cost = charge * import_price * dt_h

    export_revenue = discharge * export_price * dt_h

    hourly_profit = export_revenue - import_cost

    total_profit = pyo.value(model.profit)

    results = pd.DataFrame({
        "Hour": list(time),
        "Charge_kW": charge,
        "Discharge_kW": discharge,
        "SoC_kWh": soc,
        "SoC_Percent": soc / E_max_kwh * 100,
        "Grid_Import_kW": charge,
        "Grid_Export_kW": discharge,
        "Import_Cost_EUR": import_cost,
        "Export_Revenue_EUR": export_revenue,
        "Profit_EUR": hourly_profit
    })

    return results, total_profit


# ============================================================
# 7. MODEL 3: LOAD, GENERATION AND STORAGE (LGS)
# ============================================================
# Integrated energy management system.
# Includes load, PV, battery, dynamic electricity prices
# and nonlinear battery degradation costs.
#
# Optimization method: Convex Nonlinear Optimization
# Solver: CLARABEL


def build_lgs():

    # --------------------------------------------------------
    # Decision variables
    # --------------------------------------------------------

    x_ch = cp.Variable(T, nonneg=True, name="Charge")

    x_dis = cp.Variable(T, nonneg=True, name="Discharge")

    soc = cp.Variable(T, nonneg=True, name="SoC")

    grid_import = cp.Variable(
        T, nonneg=True, name="Grid_Import"
    )

    grid_export = cp.Variable(
        T, nonneg=True, name="Grid_Export"
    )

    # --------------------------------------------------------
    # Technical battery constraints
    # --------------------------------------------------------

    constraints = [

        x_ch <= P_ch_max_kw,

        x_dis <= P_dis_max_kw,

        soc <= E_max_kwh
    ]

    # --------------------------------------------------------
    # Battery state-of-charge balance
    # --------------------------------------------------------

    for t in time:

        charging_energy = eta_ch * x_ch[t] * dt_h

        discharging_energy = x_dis[t] * dt_h / eta_dis

        if t == 0:

            constraints.append(

                soc[t] == SoC0_kwh
                + charging_energy
                - discharging_energy
            )

        else:

            constraints.append(

                soc[t] == soc[t - 1]
                + charging_energy
                - discharging_energy
            )

    # --------------------------------------------------------
    # Building power balance
    # --------------------------------------------------------

    for t in time:

        constraints.append(

            grid_import[t]
            - grid_export[t]
            + x_dis[t]
            - x_ch[t]
            == load[t] - pv[t]
        )

    # --------------------------------------------------------
    # Terminal SoC constraint
    # --------------------------------------------------------

    constraints.append(
        soc[T - 1] >= SoC_terminal
    )

    # --------------------------------------------------------
    # Electricity trading profit
    # --------------------------------------------------------

    import_cost = cp.sum(
        cp.multiply(import_price, grid_import)
    ) * dt_h

    export_revenue = cp.sum(
        cp.multiply(export_price, grid_export)
    ) * dt_h

    trading_profit = export_revenue - import_cost

    # --------------------------------------------------------
    # Nonlinear battery degradation
    # --------------------------------------------------------

    c_flow = (
        dt_h * (x_ch + x_dis) / E_max_kwh
    )

    degradation_cost = kappa_cyc * cp.sum(
        cp.power(c_flow, beta)
    )

    # --------------------------------------------------------
    # Objective function
    # --------------------------------------------------------

    objective = cp.Maximize(
        trading_profit - degradation_cost
    )

    # Combine the objective and constraints
    problem = cp.Problem(objective, constraints)

    if not problem.is_dcp():
        raise ValueError(
            "The optimization problem violates convexity rules."
        )

    # --------------------------------------------------------
    # Solve the optimization problem
    # --------------------------------------------------------

    problem.solve(
        solver=cp.CLARABEL,
        verbose=False
    )

    if problem.status not in [
        cp.OPTIMAL,
        cp.OPTIMAL_INACCURATE
    ]:
        raise RuntimeError(
            f"LGS optimization failed: {problem.status}"
        )

    if problem.status == cp.OPTIMAL_INACCURATE:
        print("Warning: LGS solution may be inaccurate.")

    # --------------------------------------------------------
    # Extract numerical results
    # --------------------------------------------------------

    charge_value = np.asarray(x_ch.value)

    discharge_value = np.asarray(x_dis.value)

    soc_value = np.asarray(soc.value)

    import_value = np.asarray(grid_import.value)

    export_value = np.asarray(grid_export.value)

    # At equal import and export prices, multiple equivalent
    # grid schedules can exist. Remove simultaneous grid flows.
    net_grid = import_value - export_value

    import_value = np.maximum(net_grid, 0)

    export_value = np.maximum(-net_grid, 0)

    # --------------------------------------------------------
    # Calculate hourly economic results
    # --------------------------------------------------------

    hourly_import_cost = (
        import_value * import_price * dt_h
    )

    hourly_export_revenue = (
        export_value * export_price * dt_h
    )

    throughput = (
        charge_value + discharge_value
    ) * dt_h

    hourly_degradation = kappa_cyc * (

        np.maximum(throughput, 0) / E_max_kwh

    ) ** beta

    hourly_profit = (

        hourly_export_revenue
        - hourly_import_cost
        - hourly_degradation
    )

    total_profit = np.sum(hourly_profit)

    results = pd.DataFrame({

        "Hour": list(time),

        "Load_kW": load,

        "PV_kW": pv,

        "Charge_kW": charge_value,

        "Discharge_kW": discharge_value,

        "SoC_kWh": soc_value,

        "SoC_Percent": soc_value / E_max_kwh * 100,

        "Grid_Import_kW": import_value,

        "Grid_Export_kW": export_value,

        "Import_Cost_EUR": hourly_import_cost,

        "Export_Revenue_EUR": hourly_export_revenue,

        "Degradation_Cost_EUR": hourly_degradation,

        "Profit_EUR": hourly_profit
    })

    return results, total_profit


# ============================================================
# 8. SOLUTION VALIDATION
# ============================================================
# Check whether the optimized battery operation satisfies
# the main physical constraints.


def validate_battery(results):

    charge = results["Charge_kW"].to_numpy()

    discharge = results["Discharge_kW"].to_numpy()

    soc = results["SoC_kWh"].to_numpy()

    previous_soc = np.concatenate(
        ([SoC0_kwh], soc[:-1])
    )

    expected_soc = (

        previous_soc
        + eta_ch * charge * dt_h
        - discharge * dt_h / eta_dis
    )

    tolerance = 1e-5

    checks = {

        "Charging power valid":

            np.all(charge >= -tolerance)
            and np.all(
                charge <= P_ch_max_kw + tolerance
            ),

        "Discharging power valid":

            np.all(discharge >= -tolerance)
            and np.all(
                discharge <= P_dis_max_kw + tolerance
            ),

        "Battery capacity valid":

            np.all(soc >= -tolerance)
            and np.all(
                soc <= E_max_kwh + tolerance
            ),

        "SoC balance valid":

            np.allclose(
                soc,
                expected_soc,
                atol=tolerance,
                rtol=0
            ),

        "Terminal SoC valid":

            soc[-1] >= SoC_terminal - tolerance
    }

    return checks


def validate_power_balance(results):

    supply = (

        results["Grid_Import_kW"]
        + results["PV_kW"]
        + results["Discharge_kW"]
    )

    demand = (

        results["Load_kW"]
        + results["Grid_Export_kW"]
        + results["Charge_kW"]
    )

    return np.allclose(
        supply,
        demand,
        atol=1e-5,
        rtol=0
    )


# ============================================================
# 9. ECONOMIC AND TECHNICAL ANALYSIS
# ============================================================


def calculate_kpis(results, profit, model_name):

    imported_energy = (
        results["Grid_Import_kW"].sum() * dt_h
    )

    exported_energy = (
        results["Grid_Export_kW"].sum() * dt_h
    )

    total_cost = results["Import_Cost_EUR"].sum()

    total_revenue = results["Export_Revenue_EUR"].sum()

    degradation = (

        results["Degradation_Cost_EUR"].sum()

        if "Degradation_Cost_EUR" in results

        else 0.0
    )

    if "Charge_kW" in results:

        charged_energy = (
            results["Charge_kW"].sum() * dt_h
        )

        discharged_energy = (
            results["Discharge_kW"].sum() * dt_h
        )

        # Equivalent full cycles based on internal energy
        # throughput, accounting for battery efficiencies.
        internal_throughput = (

            eta_ch * charged_energy
            + discharged_energy / eta_dis
        )

        equivalent_cycles = (
            internal_throughput / (2 * E_max_kwh)
        )

        final_soc = results["SoC_kWh"].iloc[-1]

    else:

        charged_energy = 0.0

        discharged_energy = 0.0

        equivalent_cycles = 0.0

        final_soc = np.nan

    return {

        "Model": model_name,

        "Imported_Energy_kWh": imported_energy,

        "Exported_Energy_kWh": exported_energy,

        "Charged_Energy_kWh": charged_energy,

        "Discharged_Energy_kWh": discharged_energy,

        "Import_Cost_EUR": total_cost,

        "Export_Revenue_EUR": total_revenue,

        "Degradation_Cost_EUR": degradation,

        "Net_Profit_EUR": profit,

        "Equivalent_Full_Cycles": equivalent_cycles,

        "Final_SoC_kWh": final_soc
    }


# ============================================================
# 10. RESULT VISUALIZATION
# ============================================================


def plot_results(lg, storage, lgs, summary, output_dir):

    # --------------------------------------------------------
    # Figure 1: Load and PV generation
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.step(
        time, load,
        where="post",
        label="Building demand"
    )

    ax.step(
        time, pv,
        where="post",
        label="PV generation"
    )

    ax.set_title("Daily Load and PV Generation")

    ax.set_xlabel("Hour of the day")

    ax.set_ylabel("Power [kW]")

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "01_load_pv.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Figure 2: Electricity prices
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.step(
        time, import_price,
        where="post",
        label="Import price"
    )

    ax.step(
        time, export_price,
        where="post",
        label="Export price"
    )

    ax.set_title("Hourly Electricity Prices")

    ax.set_xlabel("Hour of the day")

    ax.set_ylabel("Price [EUR/kWh]")

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "02_electricity_prices.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Figure 3: LG baseline operation
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.step(
        lg["Hour"],
        lg["Grid_Import_kW"],
        where="post",
        label="Grid import"
    )

    ax.step(
        lg["Hour"],
        lg["Grid_Export_kW"],
        where="post",
        label="Grid export"
    )

    ax.set_title("Model LG: Grid Operation Without Battery")

    ax.set_xlabel("Hour")

    ax.set_ylabel("Power [kW]")

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "03_LG_grid_operation.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Figure 4: Battery storage operation
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10),
        sharex=True
    )

    axes[0].step(
        time,
        storage["Charge_kW"],
        where="post",
        label="Charging"
    )

    axes[0].step(
        time,
        storage["Discharge_kW"],
        where="post",
        label="Discharging"
    )

    axes[0].set_ylabel("Power [kW]")

    axes[0].set_title("Model S: Battery Price Arbitrage")

    axes[0].legend()

    soc_profile = np.concatenate(
        ([SoC0_kwh], storage["SoC_kWh"].to_numpy())
    )

    axes[1].plot(
        np.arange(T + 1),
        soc_profile,
        label="Battery SoC"
    )

    axes[1].axhline(
        E_max_kwh,
        linestyle="--",
        label="Maximum capacity"
    )

    axes[1].set_ylabel("Energy [kWh]")

    axes[1].legend()

    axes[2].step(
        time,
        import_price,
        where="post",
        label="Import price"
    )

    axes[2].step(
        time,
        export_price,
        where="post",
        label="Export price"
    )

    axes[2].set_ylabel("Price [EUR/kWh]")

    axes[2].set_xlabel("Hour")

    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "04_storage_optimization.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Figure 5: Integrated energy management system
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 13),
        sharex=True
    )

    axes[0].step(
        time,
        load,
        where="post",
        label="Building load"
    )

    axes[0].step(
        time,
        pv,
        where="post",
        label="PV generation"
    )

    axes[0].set_title("Model LGS: Integrated EMS")

    axes[0].set_ylabel("Power [kW]")

    axes[0].legend()

    axes[1].step(
        time,
        lgs["Charge_kW"],
        where="post",
        label="Charging"
    )

    axes[1].step(
        time,
        lgs["Discharge_kW"],
        where="post",
        label="Discharging"
    )

    axes[1].set_ylabel("Power [kW]")

    axes[1].legend()

    axes[2].step(
        time,
        lgs["Grid_Import_kW"],
        where="post",
        label="Grid import"
    )

    axes[2].step(
        time,
        lgs["Grid_Export_kW"],
        where="post",
        label="Grid export"
    )

    axes[2].set_ylabel("Power [kW]")

    axes[2].legend()

    lgs_soc_profile = np.concatenate(
        ([SoC0_kwh], lgs["SoC_kWh"].to_numpy())
    )

    axes[3].plot(
        np.arange(T + 1),
        lgs_soc_profile,
        label="Battery SoC"
    )

    axes[3].axhline(
        E_max_kwh,
        linestyle="--",
        label="Maximum capacity"
    )

    axes[3].set_ylabel("Energy [kWh]")

    axes[3].set_xlabel("Hour")

    axes[3].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "05_integrated_ems.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Figure 6: Nonlinear battery degradation
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        time,
        lgs["Degradation_Cost_EUR"]
    )

    ax.set_title("Hourly Battery Degradation Cost")

    ax.set_xlabel("Hour")

    ax.set_ylabel("Degradation Cost [EUR]")

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "06_degradation_cost.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Figure 7: Economic comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        summary["Model"],
        summary["Net_Profit_EUR"]
    )

    ax.axhline(0, linewidth=1)

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.set_title("Daily Economic Performance")

    ax.set_ylabel("Net Profit [EUR]")

    ax.grid(axis="y", alpha=0.3)

    ax.margins(y=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "07_profit_comparison.png",
        dpi=300
    )

    # --------------------------------------------------------
    # Figure 8: Grid imports with and without battery
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.step(
        time,
        lg["Grid_Import_kW"],
        where="post",
        label="Without battery"
    )

    ax.step(
        time,
        lgs["Grid_Import_kW"],
        where="post",
        label="With battery"
    )

    ax.set_title("Impact of Battery on Grid Imports")

    ax.set_xlabel("Hour")

    ax.set_ylabel("Grid Import [kW]")

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "08_grid_import_comparison.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 11. EXPORT RESULTS
# ============================================================


def export_results(lg, storage, lgs, summary, output_dir):

    input_data.to_csv(
        output_dir / "input_data.csv",
        index=False
    )

    lg.to_csv(
        output_dir / "model_LG.csv",
        index=False
    )

    storage.to_csv(
        output_dir / "model_S.csv",
        index=False
    )

    lgs.to_csv(
        output_dir / "model_LGS.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    excel_path = output_dir / "Battery_Optimization_Results.xlsx"

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl"
    ) as writer:

        input_data.to_excel(
            writer,
            sheet_name="Input_Data",
            index=False
        )

        lg.to_excel(
            writer,
            sheet_name="Model_LG",
            index=False
        )

        storage.to_excel(
            writer,
            sheet_name="Model_S",
            index=False
        )

        lgs.to_excel(
            writer,
            sheet_name="Model_LGS",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

    print("\nResults saved successfully.")

    print("Output directory:", output_dir.resolve())


# ============================================================
# 12. MAIN PROGRAM
# ============================================================


def main():

    print("\n" + "=" * 60)

    print("BATTERY ENERGY OPTIMIZATION")

    print("=" * 60)

    # Create the output folder beside this Python file
    output_dir = Path(__file__).resolve().parent / "results"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Battery specifications
    print("\n========== BATTERY PARAMETERS ==========")

    print(f"Battery capacity: {E_max_kwh} kWh")

    print(f"Maximum charging power: {P_ch_max_kw} kW")

    print(f"Maximum discharging power: {P_dis_max_kw} kW")

    print(f"Initial SoC: {SoC0_kwh} kWh")

    print(
        f"Initial SoC percentage: "
        f"{SoC0_kwh / E_max_kwh * 100:.2f}%"
    )

    print(
        f"Round-trip efficiency: "
        f"{eta_ch * eta_dis * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Execute Model 1
    # --------------------------------------------------------

    print("\nRunning Model LG...")

    lg_results, lg_profit = build_lg(

        load,
        pv,
        import_price,
        export_price,
        dt_h
    )

    print(f"LG net profit: {lg_profit:.4f} EUR")

    # --------------------------------------------------------
    # Execute Model 2
    # --------------------------------------------------------

    print("\nRunning Model S...")

    storage_results, storage_profit = build_s()

    print(f"S net profit: {storage_profit:.4f} EUR")

    # --------------------------------------------------------
    # Execute Model 3
    # --------------------------------------------------------

    print("\nRunning Model LGS...")

    lgs_results, lgs_profit = build_lgs()

    print(f"LGS net profit: {lgs_profit:.4f} EUR")

    # --------------------------------------------------------
    # Validate Model 2
    # --------------------------------------------------------

    print("\n========== MODEL S VALIDATION ==========")

    storage_checks = validate_battery(storage_results)

    for name, result in storage_checks.items():

        print(f"{name}: {result}")

    # --------------------------------------------------------
    # Validate Model 3
    # --------------------------------------------------------

    print("\n========== MODEL LGS VALIDATION ==========")

    lgs_checks = validate_battery(lgs_results)

    for name, result in lgs_checks.items():

        print(f"{name}: {result}")

    power_balance_valid = validate_power_balance(lgs_results)

    print("Power balance valid:", power_balance_valid)

    if not (

        all(storage_checks.values())

        and all(lgs_checks.values())

        and power_balance_valid
    ):
        raise RuntimeError("Solution validation failed.")

    # --------------------------------------------------------
    # Economic comparison
    # --------------------------------------------------------

    summary = pd.DataFrame([

        calculate_kpis(
            lg_results,
            lg_profit,
            "LG"
        ),

        calculate_kpis(
            storage_results,
            storage_profit,
            "S"
        ),

        calculate_kpis(
            lgs_results,
            lgs_profit,
            "LGS"
        )
    ])

    daily_improvement = lgs_profit - lg_profit

    annual_improvement = daily_improvement * 365

    print("\n========== MODEL COMPARISON ==========")

    print(summary.round(4).to_string(index=False))

    print("\n========== FINANCIAL RESULTS ==========")

    print(f"Baseline profit: {lg_profit:.2f} EUR/day")

    print(f"Battery arbitrage: {storage_profit:.2f} EUR/day")

    print(f"Integrated EMS profit: {lgs_profit:.2f} EUR/day")

    print(
        f"Daily economic improvement: "
        f"{daily_improvement:.2f} EUR/day"
    )

    print(
        f"Illustrative annual improvement: "
        f"{annual_improvement:.2f} EUR/year"
    )

    # --------------------------------------------------------
    # Save the results
    # --------------------------------------------------------

    export_results(

        lg_results,
        storage_results,
        lgs_results,
        summary,
        output_dir
    )

    # --------------------------------------------------------
    # Display the graphs
    # --------------------------------------------------------

    plot_results(

        lg_results,
        storage_results,
        lgs_results,
        summary,
        output_dir
    )


# ============================================================
# 13. EXECUTE THE PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
