

import os
import numpy as np
import meshio
import pyvista as pv


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MSH_PATH = os.path.join(PROJECT_DIR, "capsule_shell_3cm_gmsh.msh")
VTU_PATH = os.path.join(PROJECT_DIR, "capsule_shell_3cm_gmsh.vtu")


def inspect_msh(msh_path: str) -> None:
    if not os.path.exists(msh_path):
        raise FileNotFoundError(f"MSH file not found: {msh_path}")

    print("Reading mesh:")
    print(msh_path)

    mesh = meshio.read(msh_path)

    print("\nMesh points:")
    print(len(mesh.points))

    print("\nCell blocks:")
    total_cells = 0
    for block in mesh.cells:
        print(f"  {block.type}: {len(block.data)}")
        total_cells += len(block.data)

    print("\nTotal cells:", total_cells)

    tetra_blocks = [block.data for block in mesh.cells if block.type == "tetra"]
    triangle_blocks = [block.data for block in mesh.cells if block.type == "triangle"]

    if not tetra_blocks:
        raise RuntimeError("No tetrahedral cells found. The file is not a volume mesh.")

    tets = np.vstack(tetra_blocks)
    print("\nTetrahedra:", len(tets))

    if triangle_blocks:
        triangles = np.vstack(triangle_blocks)
        print("Boundary triangles:", len(triangles))
    else:
        print("Boundary triangles: not found as a separate cell block")

    points = mesh.points
    bounds_min = points.min(axis=0)
    bounds_max = points.max(axis=0)
    extents = bounds_max - bounds_min

    print("\nBounds:")
    print("  min:", bounds_min)
    print("  max:", bounds_max)
    print("  extents:", extents)

    # Оцениваем объёмы тетраэдров, чтобы проверить, что объёмные ячейки невырождены.
    p0 = points[tets[:, 0]]
    p1 = points[tets[:, 1]]
    p2 = points[tets[:, 2]]
    p3 = points[tets[:, 3]]

    volumes = np.abs(
        np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)
    ) / 6.0

    print("\nTetra volume statistics:")
    print("  min:", volumes.min())
    print("  max:", volumes.max())
    print("  mean:", volumes.mean())
    print("  total:", volumes.sum())
    print("  near-zero count:", int(np.sum(volumes < 1e-14)))

    # Конвертируем в VTU для визуализации в ParaView/PyVista.
    meshio.write(VTU_PATH, mesh)
    print("\nConverted to VTU:")
    print(VTU_PATH)


def visualize_vtu(vtu_path: str) -> None:
    print("\nOpening VTU in PyVista viewer...")
    grid = pv.read(vtu_path)

    print(grid)

    plotter = pv.Plotter()
    plotter.add_text("capsule_shell_3cm_gmsh.msh: tetrahedral volume mesh", font_size=10)

    # Показываем внешнюю поверхность объёмной сетки.
    surface = grid.extract_surface()
    plotter.add_mesh(surface, opacity=0.35, show_edges=True)

    # Показываем срез, чтобы было видно, что тетраэдры заполняют тонкий слой.
    clipped = grid.clip(normal="x", origin=(0.0, 0.0, 0.0))
    plotter.add_mesh(clipped, show_edges=True)

    plotter.show_axes()
    plotter.show()


def main() -> None:
    inspect_msh(MSH_PATH)
    visualize_vtu(VTU_PATH)


if __name__ == "__main__":
    main()