

import os
import csv
import numpy as np
import meshio

from dolfin import (
    Mesh,
    XDMFFile,
    MeshValueCollection,
    MeshFunction,
    Measure,
    dx,
    VectorFunctionSpace,
    FunctionSpace,
    TensorFunctionSpace,
    TrialFunction,
    TestFunction,
    Function,
    Constant,
    DirichletBC,
    SubDomain,
    Identity,
    sym,
    grad,
    tr,
    inner,
    dot,
    FacetNormal,
    solve,
    File,
    sqrt,
    project,
    dev,
)


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "fenics_results", "mechanical_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MSH_PATH = os.path.join(PROJECT_DIR, "capsule_shell_3cm_gmsh.msh")
MESH_XDMF = os.path.join(RESULTS_DIR, "capsule_volume_mesh.xdmf")
FACETS_XDMF = os.path.join(RESULTS_DIR, "capsule_facets.xdmf")

DISPLACEMENT_PVD = os.path.join(RESULTS_DIR, "displacement.pvd")
DISPLACEMENT_MAGNITUDE_PVD = os.path.join(RESULTS_DIR, "displacement_magnitude.pvd")
VON_MISES_PVD = os.path.join(RESULTS_DIR, "von_mises_stress.pvd")
STRAIN_NORM_PVD = os.path.join(RESULTS_DIR, "strain_norm.pvd")
STRESS_TENSOR_PVD = os.path.join(RESULTS_DIR, "stress_tensor.pvd")
STRAIN_TENSOR_PVD = os.path.join(RESULTS_DIR, "strain_tensor.pvd")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "mechanical_summary.csv")

# Идентификаторы граничных маркеров.
OUTER_MARKER = 1
INNER_MARKER = 2

# Параметры материала, близкие к алюминиевому сплаву.
E = 70.0e9       # Модуль Юнга, Па
NU = 0.33        # Коэффициент Пуассона
YIELD_STRESS = 250.0e6  # Па, приближённый предел текучести алюминиевого сплава

# Оценка аэродинамического давления по аналогии с референсной статьёй:
# Re = rho * v * L / eta,
# p = Cx * rho * v^2 / 2.
AIR_DENSITY = 0.000355       # rho, кг / м^3
VELOCITY = 11200.0           # v, м / с
DYNAMIC_VISCOSITY = 1.46e-5  # eta, Па * с
CHARACTERISTIC_LENGTH = 2.3  # L, м
DRAG_COEFFICIENT = 0.5       # Cx

REYNOLDS_NUMBER = AIR_DENSITY * VELOCITY * CHARACTERISTIC_LENGTH / DYNAMIC_VISCOSITY
PRESSURE = DRAG_COEFFICIENT * AIR_DENSITY * VELOCITY ** 2 / 2.0


class TopClamp(SubDomain):
    def __init__(self, z_max: float, clamp_height: float):
        super().__init__()
        self.z_limit = z_max - clamp_height

    def inside(self, x, on_boundary):
        return on_boundary and x[2] >= self.z_limit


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
        raise RuntimeError("No tetra cells found in the .msh file.")

    if len(triangle_blocks) < 2:
        raise RuntimeError(
            "Expected at least two triangle blocks: outer and inner shell surfaces."
        )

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

    print("Converted Gmsh mesh:")
    print("  points:", len(points))
    print("  tetrahedra:", len(tetra_cells))
    print("  boundary triangles:", len(triangle_cells))
    print("  triangle block mean radii:", mean_radii)
    print("  outer triangle block index:", outer_block_index)
    print("Wrote:")
    print(" ", MESH_XDMF)
    print(" ", FACETS_XDMF)


def load_fenics_mesh():
    mesh = Mesh()

    with XDMFFile(MESH_XDMF) as infile:
        infile.read(mesh)

    mvc = MeshValueCollection("size_t", mesh, 2)
    with XDMFFile(FACETS_XDMF) as infile:
        infile.read(mvc, "name_to_read")

    facet_markers = MeshFunction("size_t", mesh, mvc)

    return mesh, facet_markers


def strain(u):
    return sym(grad(u))


def stress(u):
    mu = Constant(E / (2.0 * (1.0 + NU)))
    lmbda = Constant(E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)))
    return lmbda * tr(strain(u)) * Identity(3) + 2.0 * mu * strain(u)


def solve_linear_elasticity(mesh: Mesh, facet_markers: MeshFunction) -> Function:
    V = VectorFunctionSpace(mesh, "Lagrange", 1)

    u = TrialFunction(V)
    v = TestFunction(V)

    coordinates = mesh.coordinates()
    z_max = float(np.max(coordinates[:, 2]))
    z_min = float(np.min(coordinates[:, 2]))
    height = z_max - z_min

    # Закрепляем примерно верхние 5 процентов высоты капсулы.
    clamp_height = 0.05 * height
    top_clamp = TopClamp(z_max=z_max, clamp_height=clamp_height)
    bc = DirichletBC(V, Constant((0.0, 0.0, 0.0)), top_clamp)

    ds = Measure("ds", domain=mesh, subdomain_data=facet_markers)
    n = FacetNormal(mesh)

    # Положительное давление действует внутрь, противоположно внешней нормали.
    pressure = Constant(PRESSURE)
    traction = -pressure * n

    a = inner(stress(u), strain(v)) * dx
    L = dot(traction, v) * ds(OUTER_MARKER)

    u_sol = Function(V, name="displacement")

    print("\nSolving linear elasticity problem...")
    print("  Young modulus E:", E)
    print("  Poisson ratio nu:", NU)
    print("  yield stress:", YIELD_STRESS)
    print("  air density rho:", AIR_DENSITY)
    print("  velocity v:", VELOCITY)
    print("  dynamic viscosity eta:", DYNAMIC_VISCOSITY)
    print("  characteristic length L:", CHARACTERISTIC_LENGTH)
    print("  drag coefficient Cx:", DRAG_COEFFICIENT)
    print("  Reynolds number Re:", REYNOLDS_NUMBER)
    print("  pressure p = Cx * rho * v^2 / 2:", PRESSURE)
    print("  z_min:", z_min)
    print("  z_max:", z_max)
    print("  fixed top band height:", clamp_height)

    solve(a == L, u_sol, bc)

    return u_sol


def postprocess_and_save(mesh: Mesh, u_sol: Function) -> None:
    scalar_space = FunctionSpace(mesh, "Lagrange", 1)
    tensor_space = TensorFunctionSpace(mesh, "Lagrange", 1)

    File(DISPLACEMENT_PVD) << u_sol

    u_mag = project(sqrt(dot(u_sol, u_sol)), scalar_space)
    u_mag.rename("displacement_magnitude", "displacement_magnitude")
    File(DISPLACEMENT_MAGNITUDE_PVD) << u_mag

    eps_tensor = project(strain(u_sol), tensor_space)
    eps_tensor.rename("strain_tensor", "strain_tensor")
    File(STRAIN_TENSOR_PVD) << eps_tensor

    eps_expr = strain(u_sol)
    eps_norm = project(sqrt(inner(eps_expr, eps_expr)), scalar_space)
    eps_norm.rename("strain_norm", "strain_norm")
    File(STRAIN_NORM_PVD) << eps_norm

    sigma_tensor = project(stress(u_sol), tensor_space)
    sigma_tensor.rename("stress_tensor", "stress_tensor")
    File(STRESS_TENSOR_PVD) << sigma_tensor

    sigma_expr = stress(u_sol)
    s_dev = dev(sigma_expr)
    von_mises = project(sqrt(1.5 * inner(s_dev, s_dev)), scalar_space)
    von_mises.rename("von_mises_stress", "von_mises_stress")
    File(VON_MISES_PVD) << von_mises

    max_u = float(u_mag.vector().max())
    min_u = max(0.0, float(u_mag.vector().min()))

    max_strain = float(eps_norm.vector().max())
    min_strain = max(0.0, float(eps_norm.vector().min()))

    max_von_mises = float(von_mises.vector().max())
    min_von_mises = max(0.0, float(von_mises.vector().min()))

    safety_factor = YIELD_STRESS / max_von_mises if max_von_mises > 0.0 else float("inf")

    with open(SUMMARY_CSV, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["quantity", "value", "unit"])
        writer.writerow(["Young modulus E", E, "Pa"])
        writer.writerow(["Poisson ratio nu", NU, "-"])
        writer.writerow(["yield stress", YIELD_STRESS, "Pa"])
        writer.writerow(["air density rho", AIR_DENSITY, "kg/m^3"])
        writer.writerow(["velocity v", VELOCITY, "m/s"])
        writer.writerow(["dynamic viscosity eta", DYNAMIC_VISCOSITY, "Pa*s"])
        writer.writerow(["characteristic length L", CHARACTERISTIC_LENGTH, "m"])
        writer.writerow(["drag coefficient Cx", DRAG_COEFFICIENT, "-"])
        writer.writerow(["Reynolds number", REYNOLDS_NUMBER, "-"])
        writer.writerow(["pressure", PRESSURE, "Pa"])
        writer.writerow(["min displacement magnitude", min_u, "m"])
        writer.writerow(["max displacement magnitude", max_u, "m"])
        writer.writerow(["min strain norm", min_strain, "-"])
        writer.writerow(["max strain norm", max_strain, "-"])
        writer.writerow(["min von Mises stress", min_von_mises, "Pa"])
        writer.writerow(["max von Mises stress", max_von_mises, "Pa"])
        writer.writerow(["safety factor", safety_factor, "-"])

    print("\nResults:")
    print("  min |u|:", min_u, "m")
    print("  max |u|:", max_u, "m")
    print("  min |epsilon|:", min_strain)
    print("  max |epsilon|:", max_strain)
    print("  min von Mises:", min_von_mises, "Pa")
    print("  max von Mises:", max_von_mises, "Pa")
    print("  safety factor n = sigma_yield / sigma_vm_max:", safety_factor)

    if safety_factor > 1.0:
        print("  Interpretation: n > 1, the material does not reach the yield stress in this model.")
    else:
        print("  Interpretation: n < 1, plastic deformation is possible in this model.")

    print("\nSaved ParaView files:")
    print(" ", DISPLACEMENT_PVD)
    print(" ", DISPLACEMENT_MAGNITUDE_PVD)
    print(" ", STRAIN_TENSOR_PVD)
    print(" ", STRAIN_NORM_PVD)
    print(" ", STRESS_TENSOR_PVD)
    print(" ", VON_MISES_PVD)
    print("\nSaved summary:")
    print(" ", SUMMARY_CSV)




def main() -> None:
    print("Project directory:", PROJECT_DIR)
    print("Results directory:", RESULTS_DIR)

    read_msh_and_write_xdmf()
    mesh, facet_markers = load_fenics_mesh()
    u_sol = solve_linear_elasticity(mesh, facet_markers)
    postprocess_and_save(mesh, u_sol)


if __name__ == "__main__":
    main()
