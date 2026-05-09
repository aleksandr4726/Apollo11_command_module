import os
import time
import threading
import numpy as np
import trimesh
import gmsh


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_STL = os.path.join(PROJECT_DIR, "Dragon_capsule_simple.stl")
OUT_DIR = PROJECT_DIR

SCALE_TO_METERS = True
TARGET_DIAMETER_M = 3.9


WALL_THICKNESS = 0.03
LAYERS_ACROSS_THICKNESS = 4
VOLUME_MESH_SIZE = WALL_THICKNESS / LAYERS_ACROSS_THICKNESS

CLEAN_OUTER_STL = os.path.join(OUT_DIR, "capsule_outer_clean.stl")
SHELL_STL = os.path.join(OUT_DIR, f"capsule_shell_{int(WALL_THICKNESS * 100)}cm.stl")
GMSH_MSH = os.path.join(OUT_DIR, f"capsule_shell_{int(WALL_THICKNESS * 100)}cm_gmsh.msh")

PRINT_EVERY_SECONDS = 30
SOFT_TIMEOUT_SECONDS = 10 * 60


def boundary_edge_count(mesh: trimesh.Trimesh) -> int:
    faces = mesh.faces
    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
    ])
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts == 1))


def print_check(mesh: trimesh.Trimesh, title: str) -> None:
    print(f"\n{title}")
    print("vertices:", len(mesh.vertices))
    print("faces:", len(mesh.faces))
    print("watertight:", mesh.is_watertight)
    print("boundary edges:", boundary_edge_count(mesh))
    print("volume:", mesh.volume)
    print("area:", mesh.area)
    print("extents:", mesh.extents)
    print("components:", len(mesh.split(only_watertight=False)))


def load_and_clean_outer(input_path: str, output_path: str) -> trimesh.Trimesh:
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)

    mesh = trimesh.load(input_path, force="mesh")

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("STL did not load as a Trimesh object.")

    mesh.remove_infinite_values()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    mesh.fix_normals()

    if SCALE_TO_METERS:
        current_diameter = max(mesh.extents[0], mesh.extents[1])
        scale_factor = TARGET_DIAMETER_M / current_diameter
        mesh.apply_scale(scale_factor)

    mesh.apply_translation(-mesh.centroid)

    mesh.remove_infinite_values()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    mesh.fix_normals()

    mesh.export(output_path)
    print_check(mesh, "Outer clean mesh")

    return mesh


def make_shell_from_outer(
    outer: trimesh.Trimesh,
    thickness: float,
    output_path: str
) -> trimesh.Trimesh:
    outer = outer.copy()
    outer.fix_normals()

    vertices_outer = outer.vertices.copy()
    faces_outer = outer.faces.copy()
    normals = outer.vertex_normals.copy()

    if np.any(~np.isfinite(normals)):
        raise ValueError("Non-finite normals found.")

    vertices_inner = vertices_outer - thickness * normals
    n = len(vertices_outer)

    faces_new = []
    faces_new.extend(faces_outer)
    faces_new.extend(faces_outer[:, ::-1] + n)

    shell = trimesh.Trimesh(
        vertices=np.vstack([vertices_outer, vertices_inner]),
        faces=np.asarray(faces_new, dtype=np.int64),
        process=False,
    )

    shell.remove_infinite_values()
    shell.update_faces(shell.nondegenerate_faces())
    shell.remove_unreferenced_vertices()

    shell.export(output_path)
    print_check(shell, "Shell mesh")

    expected_volume = outer.area * thickness
    print("\nExpected shell volume by area * thickness:")
    print(expected_volume)
    print("Actual shell volume:")
    print(shell.volume)

    return shell


def start_progress_timer(stop_event: threading.Event) -> threading.Thread:
    start_time = time.time()

    def worker() -> None:
        while not stop_event.wait(PRINT_EVERY_SECONDS):
            elapsed = time.time() - start_time
            print(f"[timer] elapsed: {elapsed / 60:.1f} min")
            if elapsed > SOFT_TIMEOUT_SECONDS:
                print(
                    "[timer] More than 10 minutes passed. "
                    "If Gmsh is stuck on boundary recovery, stop the run."
                )

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread


def gmsh_volume_mesh_from_shell(shell_path: str, output_msh: str) -> None:
    if not os.path.exists(shell_path):
        raise FileNotFoundError(shell_path)

    gmsh.initialize()
    gmsh.model.add("capsule_thin_shell")

    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("General.Verbosity", 5)

        print("\nLoading shell STL into Gmsh:")
        print(shell_path)

        gmsh.merge(shell_path)
        gmsh.model.mesh.createTopology(
            makeSimplyConnected=True,
            exportDiscrete=True,
        )

        surfaces = gmsh.model.getEntities(2)
        print("Gmsh surfaces:", len(surfaces))

        if not surfaces:
            raise RuntimeError("Gmsh did not find surface entities.")

        surface_tags = [tag for dim, tag in surfaces]

        surface_loop = gmsh.model.geo.addSurfaceLoop(surface_tags)
        gmsh.model.geo.addVolume([surface_loop])
        gmsh.model.geo.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", VOLUME_MESH_SIZE * 0.75)
        gmsh.option.setNumber("Mesh.MeshSizeMax", VOLUME_MESH_SIZE)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.AngleToleranceFacetOverlap", 1e-8)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)

        print("\nGenerating 3D tetrahedral mesh in Gmsh...")
        print("If the shell has real self-intersections, Gmsh will still fail.")
        print("Wall thickness:", WALL_THICKNESS)
        print("Requested layers across thickness:", LAYERS_ACROSS_THICKNESS)
        print("Target volume mesh size:", VOLUME_MESH_SIZE)
        print("Warning: this can create many more tetrahedra than the coarse mesh.")

        stop_event = threading.Event()
        timer_thread = start_progress_timer(stop_event)

        start = time.time()
        try:
            gmsh.model.mesh.generate(3)
        finally:
            stop_event.set()
            timer_thread.join(timeout=1)

        elapsed = time.time() - start
        print(f"Mesh generation finished in {elapsed:.1f} s")

        elem_types, elem_tags, _ = gmsh.model.mesh.getElements(3)

        num_tetra = 0

        for elem_type, tags in zip(elem_types, elem_tags):
            name, *_ = gmsh.model.mesh.getElementProperties(elem_type)
            print(f"3D element type: {name}, count: {len(tags)}")

            if "Tetrahedron" in name:
                num_tetra += len(tags)

        print("Tetrahedra:", num_tetra)

        if num_tetra == 0:
            raise RuntimeError("Gmsh finished but generated no tetrahedra.")

        gmsh.write(output_msh)
        print("\nSaved Gmsh volume mesh:")
        print(output_msh)

    finally:
        gmsh.finalize()


def main() -> None:
    outer = load_and_clean_outer(INPUT_STL, CLEAN_OUTER_STL)

    if not outer.is_watertight or boundary_edge_count(outer) != 0:
        raise RuntimeError("Outer STL is not watertight. Fix the outer model first.")

    shell = make_shell_from_outer(
        outer=outer,
        thickness=WALL_THICKNESS,
        output_path=SHELL_STL,
    )

    if not shell.is_watertight or boundary_edge_count(shell) != 0:
        raise RuntimeError("Shell is not watertight. Gmsh will not build a volume mesh.")

    gmsh_volume_mesh_from_shell(SHELL_STL, GMSH_MSH)


if __name__ == "__main__":
    main()