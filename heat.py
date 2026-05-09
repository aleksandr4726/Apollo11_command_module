

import os
import numpy as np
import meshio

from dolfin import (
    Mesh,
    XDMFFile,
    MeshValueCollection,
    MeshFunction,
    Measure,
    dx,
    FunctionSpace,
    TrialFunction,
    TestFunction,
    Function,
    Constant,
    FacetNormal,
    dot,
    grad,
    inner,
    lhs,
    rhs,
    solve,
    File,
)


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "heat_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MSH_PATH = os.path.join(PROJECT_DIR, "capsule_shell_3cm_gmsh.msh")
MESH_XDMF = os.path.join(RESULTS_DIR, "capsule_volume_mesh.xdmf")
FACETS_XDMF = os.path.join(RESULTS_DIR, "capsule_facets.xdmf")
TEMPERATURE_PVD = os.path.join(RESULTS_DIR, "temperature.pvd")

OUTER_MARKER = 1
INNER_MARKER = 2

# Параметры материала: приближённые значения для алюминиевого сплава.
RHO_SOLID = 2700.0      # кг / м^3
HEAT_CAPACITY = 900.0   # Дж / (кг К)
THERMAL_CONDUCTIVITY = 205.0  # Вт / (м К)

# Начальная температура.
T0 = 300.0  # К

# Шаги по времени.
T_END = 20.0  # с
DT = 0.1      # с

# Аэродинамические параметры взяты не произвольно:
# тепловой поток в точке торможения оценивается по корреляции типа Саттона — Грейвса
# q_stag = K * sqrt(rho_air / R_n) * v^3.
AIR_DENSITY = 0.000355  # кг / м^3
VELOCITY = 11200.0      # м / с
NOSE_RADIUS = 1.5       # м, приближённый масштаб кривизны нижнего теплозащитного экрана
SUTTON_GRAVES_K = 1.83e-4  # инженерный коэффициент в СИ-подобных единицах для оценки входа в атмосферу Земли

# Направление набегающего потока.
# В этой геометрии широкая нижняя теплозащитная сторона имеет внешние нормали в основном
# в направлении -Z. Чтобы нагревать этот нижний экран, вектор набегающего потока должен
# быть направлен вдоль +Z, потому что множитель нагрева равен max(0, -n · e).
FLOW_DIRECTION = np.array([0.0, 0.0, 1.0], dtype=float)
FLOW_DIRECTION /= np.linalg.norm(FLOW_DIRECTION)

# Угловая концентрация нагрева.
# alpha=1 соответствует косинусному нагреву; alpha>1 концентрирует нагрев около области торможения.
HEATING_ALPHA = 1.5



def read_msh_and_write_xdmf() -> None:
    if not os.path.exists(MSH_PATH):
        raise FileNotFoundError(f"Mesh file not found: {MSH_PATH}")

    msh = meshio.read(MSH_PATH)
    points = msh.points
    centroid = points.mean(axis=0)

    tetra_blocks = []
    triangle_blocks = []

    for block in msh.cells:
        if block.type == "tetra":
            tetra_blocks.append(block.data)
        elif block.type == "triangle":
            triangle_blocks.append(block.data)

    if not tetra_blocks:
        raise RuntimeError("No tetra cells found in .msh file.")
    if len(triangle_blocks) < 2:
        raise RuntimeError("Expected at least two triangle blocks: outer and inner shell surfaces.")

    tetra_cells = np.vstack(tetra_blocks)

    mean_radii = []
    for triangles in triangle_blocks:
        tri_centers = points[triangles].mean(axis=1)
        radii = np.linalg.norm(tri_centers - centroid, axis=1)
        mean_radii.append(float(np.mean(radii)))

    outer_block_index = int(np.argmax(mean_radii))

    all_triangles = []
    all_markers = []
    for i, triangles in enumerate(triangle_blocks):
        marker = OUTER_MARKER if i == outer_block_index else INNER_MARKER
        all_triangles.append(triangles)
        all_markers.append(np.full(len(triangles), marker, dtype=np.int32))

    triangle_cells = np.vstack(all_triangles)
    triangle_markers = np.concatenate(all_markers)

    volume_mesh = meshio.Mesh(
        points=points,
        cells=[("tetra", tetra_cells)],
    )

    facet_mesh = meshio.Mesh(
        points=points,
        cells=[("triangle", triangle_cells)],
        cell_data={"name_to_read": [triangle_markers]},
    )

    meshio.write(MESH_XDMF, volume_mesh)
    meshio.write(FACETS_XDMF, facet_mesh)

    print("Converted mesh:")
    print("  points:", len(points))
    print("  tetrahedra:", len(tetra_cells))
    print("  boundary triangles:", len(triangle_cells))
    print("  triangle block mean radii:", mean_radii)
    print("  outer triangle block index:", outer_block_index)


def load_fenics_mesh():
    mesh = Mesh()

    with XDMFFile(MESH_XDMF) as infile:
        infile.read(mesh)

    mvc = MeshValueCollection("size_t", mesh, 2)
    with XDMFFile(FACETS_XDMF) as infile:
        infile.read(mvc, "name_to_read")

    facet_markers = MeshFunction("size_t", mesh, mvc)
    return mesh, facet_markers


def estimate_stagnation_heat_flux() -> float:
    q_stag = SUTTON_GRAVES_K * np.sqrt(AIR_DENSITY / NOSE_RADIUS) * VELOCITY ** 3
    return float(q_stag)


def solve_heat_problem(mesh: Mesh, facet_markers: MeshFunction) -> Function:
    V = FunctionSpace(mesh, "Lagrange", 1)

    T = TrialFunction(V)
    v = TestFunction(V)

    T_old = Function(V, name="temperature")
    T_old.assign(Constant(T0))

    T_new = Function(V, name="temperature")

    ds = Measure("ds", domain=mesh, subdomain_data=facet_markers)
    n = FacetNormal(mesh)

    rho_c = Constant(RHO_SOLID * HEAT_CAPACITY)
    k = Constant(THERMAL_CONDUCTIVITY)
    dt = Constant(DT)

    q_stag_value = estimate_stagnation_heat_flux()
    q_stag = Constant(q_stag_value)

    ex, ey, ez = FLOW_DIRECTION.tolist()
    flow = Constant((float(ex), float(ey), float(ez)))

    # Набегающий тепловой поток прикладывается к поверхностям, обращённым к потоку:
    # cos_theta = max(0, -n dot e).
    # В старом стеке FEniCS/UFL нет прямого max, поэтому используем гладкую положительную часть:
    # positive_part(a) ~= 0.5 * (a + sqrt(a^2 + eps)).
    a = -dot(n, flow)
    eps_smooth = Constant(1e-8)
    positive_part = 0.5 * (a + (a * a + eps_smooth) ** 0.5)
    heat_flux = q_stag * positive_part ** Constant(HEATING_ALPHA)

    # Слабая форма метода Эйлера назад:
    # integral rho c (T - T_old)/dt v dx + integral k grad T grad v dx
    # = integral_outer q v ds.
    F = (
        rho_c * (T - T_old) / dt * v * dx
        + k * inner(grad(T), grad(v)) * dx
        - heat_flux * v * ds(OUTER_MARKER)
    )

    a_form = lhs(F)
    L_form = rhs(F)

    temperature_file = File(TEMPERATURE_PVD)
    temperature_file << (T_old, 0.0)

    print("\nSolving transient heat conduction...")
    print("  rho solid:", RHO_SOLID)
    print("  heat capacity:", HEAT_CAPACITY)
    print("  thermal conductivity:", THERMAL_CONDUCTIVITY)
    print("  initial temperature:", T0)
    print("  air density:", AIR_DENSITY)
    print("  velocity:", VELOCITY)
    print("  nose radius:", NOSE_RADIUS)
    print("  Sutton-Graves K:", SUTTON_GRAVES_K)
    print("  estimated stagnation heat flux:", q_stag_value, "W/m^2")
    print("  flow direction:", FLOW_DIRECTION)
    print("  heating law: q = q_stag * max(0, -n dot flow)^alpha")
    print("  total time:", T_END)
    print("  dt:", DT)

    t = 0.0
    step = 0
    n_steps = int(round(T_END / DT))

    while step < n_steps:
        t += DT
        step += 1

        solve(a_form == L_form, T_new)
        T_old.assign(T_new)

        if step % 10 == 0 or step == n_steps:
            temperature_file << (T_new, t)
            print(
                f"step {step:4d}/{n_steps}, "
                f"t = {t:8.3f} s, "
                f"T_min = {T_new.vector().min():10.3f} K, "
                f"T_max = {T_new.vector().max():10.3f} K"
            )

    print("\nSaved temperature result:")
    print(TEMPERATURE_PVD)

    return T_new


def main() -> None:
    print("Project directory:", PROJECT_DIR)
    print("Results directory:", RESULTS_DIR)

    read_msh_and_write_xdmf()
    mesh, facet_markers = load_fenics_mesh()
    solve_heat_problem(mesh, facet_markers)


if __name__ == "__main__":
    main()