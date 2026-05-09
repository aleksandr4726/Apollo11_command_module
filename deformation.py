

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
    VectorFunctionSpace,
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
    FunctionSpace,
)


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "fenics_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MSH_PATH = os.path.join(PROJECT_DIR, "capsule_shell_3cm_gmsh.msh")

MESH_XDMF = os.path.join(RESULTS_DIR, "capsule_volume_mesh.xdmf")
FACETS_XDMF = os.path.join(RESULTS_DIR, "capsule_facets.xdmf")

DISPLACEMENT_PVD = os.path.join(RESULTS_DIR, "displacement.pvd")
DISPLACEMENT_MAGNITUDE_PVD = os.path.join(RESULTS_DIR, "displacement_magnitude.pvd")


# Физические параметры для оболочки, близкой к алюминиевой.
E = 70.0e9  # Модуль Юнга, Па
NU = 0.33   # Коэффициент Пуассона

# Re = rho * v * L / eta,
# p = Cx * rho * v^2 / 2.
# упрощённые характерные значения для участка движения в верхних слоях атмосферы.
AIR_DENSITY = 0.000355       # rho, кг / м^3
VELOCITY = 11200.0           # v, м / с
DYNAMIC_VISCOSITY = 1.46e-5  # eta, Па * с
CHARACTERISTIC_LENGTH = 2.3  # L, м
DRAG_COEFFICIENT = 0.5       # Cx

REYNOLDS_NUMBER = AIR_DENSITY * VELOCITY * CHARACTERISTIC_LENGTH / DYNAMIC_VISCOSITY
PRESSURE = DRAG_COEFFICIENT * AIR_DENSITY * VELOCITY ** 2 / 2.0

# Идентификаторы граничных маркеров.
OUTER_MARKER = 1
INNER_MARKER = 2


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

    # Определяем, какой блок треугольников является внешней поверхностью.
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
        all_markers.append(
            np.full(len(triangles), marker, dtype=np.int32)
        )

    triangle_cells = np.vstack(all_triangles)
    triangle_markers = np.concatenate(all_markers)

    print("Converted Gmsh mesh:")
    print("  points:", len(points))
    print("  tetrahedra:", len(tetra_cells))
    print("  boundary triangles:", len(triangle_cells))
    print("  triangle block mean radii:", mean_radii)
    print("  outer triangle block index:", outer_block_index)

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


def solve_linear_elasticity(mesh: Mesh, facet_markers: MeshFunction) -> Function:
    V = VectorFunctionSpace(mesh, "Lagrange", 1)

    u = TrialFunction(V)
    v = TestFunction(V)

    mu = Constant(E / (2.0 * (1.0 + NU)))
    lmbda = Constant(E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)))

    def eps(w):
        return sym(grad(w))

    def sigma(w):
        return lmbda * tr(eps(w)) * Identity(3) + 2.0 * mu * eps(w)

    coordinates = mesh.coordinates()
    z_max = float(np.max(coordinates[:, 2]))
    z_min = float(np.min(coordinates[:, 2]))
    height = z_max - z_min

    clamp_height = 0.05 * height
    top_clamp = TopClamp(z_max=z_max, clamp_height=clamp_height)
    bc = DirichletBC(V, Constant((0.0, 0.0, 0.0)), top_clamp)

    ds = Measure("ds", domain=mesh, subdomain_data=facet_markers)
    n = FacetNormal(mesh)

    pressure = Constant(PRESSURE)
    traction = -pressure * n

    a = inner(sigma(u), eps(v)) * dx
    L = dot(traction, v) * ds(OUTER_MARKER)

    u_sol = Function(V, name="displacement")

    print("\nSolving linear elasticity problem...")
    print("  Young modulus E:", E)
    print("  Poisson ratio nu:", NU)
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


def save_results(mesh: Mesh, u_sol: Function) -> None:
    File(DISPLACEMENT_PVD) << u_sol

    scalar_space = FunctionSpace(mesh, "Lagrange", 1)
    u_mag = project(sqrt(dot(u_sol, u_sol)), scalar_space)
    u_mag.rename("displacement_magnitude", "displacement_magnitude")

    File(DISPLACEMENT_MAGNITUDE_PVD) << u_mag

    max_u = float(u_mag.vector().max())
    min_u = float(u_mag.vector().min())

    print("\nResults:")
    print("  min |u|:", min_u, "m")
    print("  max |u|:", max_u, "m")
    print("\nSaved ParaView files:")
    print(" ", DISPLACEMENT_PVD)
    print(" ", DISPLACEMENT_MAGNITUDE_PVD)


print("Project directory:", PROJECT_DIR)
print("Results directory:", RESULTS_DIR)
read_msh_and_write_xdmf()
mesh, facet_markers = load_fenics_mesh()
u_sol = solve_linear_elasticity(mesh, facet_markers)
save_results(mesh, u_sol)