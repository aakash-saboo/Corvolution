import numpy as np
import torch
import trimesh
import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import seaborn as sns


def norm(x):
    return np.linalg.norm(x, axis=-1)

def cross(vec_A, vec_B):
    return np.cross(vec_A, vec_B, axis=-1)


def face_coords(verts, faces):
    coords = verts[faces]  # (Nf,3,3)
    return coords


def normalize(x, divide_eps=1e-6, highdim=False):
    """
    Computes norm^2 of an array of vectors. Given (shape,d), returns (shape) after norm along last dimension
    """
    if(len(x.shape) == 1):
        raise ValueError("called normalize() on single vector of dim " +
                         str(x.shape) + " are you sure?")
    if(not highdim and x.shape[-1] > 4):
        raise ValueError("called normalize() with large last dimension " +
                         str(x.shape) + " are you sure?")
    return x / (norm(x) + divide_eps)[...,np.newaxis]

def face_normals(verts, faces, normalized=True):
    coords = face_coords(verts, faces)
    vec_A = coords[:, 1, :] - coords[:, 0, :]
    vec_B = coords[:, 2, :] - coords[:, 0, :]
    raw_normal = cross(vec_A, vec_B)

    if normalized:
        return normalize(raw_normal)

    return raw_normal

def neighborhood_normal(points):
    (_, _, vh) = np.linalg.svd(points, full_matrices=False)
    normal = vh[:,2,:]
    return normal / np.linalg.norm(normal,axis=-1, keepdims=True)

def mesh_vertex_normals(verts, faces):
    face_n = face_normals(verts, faces)
    vertex_normals = np.zeros(verts.shape)
    for i in range(3):
        np.add.at(vertex_normals, faces[:,i], face_n)

    vertex_normals = vertex_normals / np.linalg.norm(vertex_normals,axis=-1,keepdims=True)

    return vertex_normals

def find_knn(source, target, k, largest=False):
    """
    Input:
        source (Ns,3)
        target (Nt,3)
        k (int)
        largest (bool, optional): _description_. Defaults to False.
    Output:
        _type_: _description_
    """
    S, _ = source.shape
    T, _ = target.shape
    
    s = np.sum(source**2, axis=1)
    t = np.sum(target**2, axis=1)
    st = np.matmul(s, t.transpose(1,0))
    s = np.repeat(s[np.newaxis,:], repeats=T, axis=0)
    t = np.repeat(t[np.newaxis,:], repeats=S, axis=0)
    
    dist = s.transpose(1,0) + t - 2*st
    dist_torch = torch.from_numpy(dist)
    dists_torch, indices_torch = torch.topk(dist_torch, k=k, largest=largest)
    
    return dists_torch.numpy(), indices_torch.numpy()
    
def vertex_normals(verts, faces, n_neighbors_cloud=30):
    """
    Input:
        verts (Nv,3)
        faces (Nf,3)
        n_neighbors_cloud (int) optional
    Output:
        normals (Nv,3)
    """
    # point cloud
    if faces.size == 0:    
        _, neigh_inds = find_knn(verts, verts, n_neighbors_cloud, omit_diagonal=True, method='cpu_kd')
        neigh_points = verts[neigh_inds,:]
        neigh_points = neigh_points - verts[:,np.newaxis,:]
        normals = neighborhood_normal(neigh_points)
    # mesh
    else:
        normals = mesh_vertex_normals(verts, faces)

        # if any are NaN, wiggle slightly and recompute
        bad_normals_mask = np.isnan(normals).any(axis=1, keepdims=True)
        if bad_normals_mask.any():
            bbox = np.amax(verts, axis=0) - np.amin(verts, axis=0)
            scale = np.linalg.norm(bbox) * 1e-4
            wiggle = (np.random.RandomState(seed=777).rand(*verts.shape)-0.5) * scale
            wiggle_verts = verts + bad_normals_mask * wiggle
            normals = mesh_vertex_normals(wiggle_verts, faces)

        # if still NaN assign random normals (probably means unreferenced verts in mesh)
        bad_normals_mask = np.isnan(normals).any(axis=1)
        if bad_normals_mask.any():
            normals[bad_normals_mask,:] = (np.random.RandomState(seed=777).rand(*verts.shape)-0.5)[bad_normals_mask,:]
            normals = normals / np.linalg.norm(normals, axis=-1)[:,np.newaxis]

    if np.any(np.isnan(normals)): 
        raise ValueError("NaN normals :(")

    return normals


def custom_collate(batch):
    input_dicts, target_dicts, faces_list = zip(*batch)
    
    # Batch the input dictionaries
    batched_input = {}
    for key in input_dicts[0].keys():
        if key == 'subject_name':
            batched_input[key] = [d[key] for d in input_dicts]
        elif key in ('midpoint_vertices', 'midpoint_age'):
            values = [d[key] for d in input_dicts]
            if values[0] is None:
                batched_input[key] = None
            else:
                batched_input[key] = torch.stack(values)
        else:
            batched_input[key] = torch.stack([d[key] for d in input_dicts])
    
    # Batch the target dictionaries  
    batched_target = {}
    for key in target_dicts[0].keys():
        if key == 'subject_name':
            batched_target[key] = [d[key] for d in target_dicts]
        else:
            batched_target[key] = torch.stack([d[key] for d in target_dicts])
    
    return batched_input, batched_target, torch.LongTensor(faces_list[0]).unsqueeze(0)  # faces are all the same. Face size: (1, Nf, 3)


def compute_face_normal_batched(v, f):
    """
    compute the normal of each face
    Input:
        v (B, Nv, 3)
        f (B, Nf, 3)
    Output:
        n_f (B, Nf, 3)
    """
    v_f = v[:, f[0]]
    # compute normals of faces
    n_f = torch.cross(v_f[:,:,1]-v_f[:,:,0], v_f[:,:,2]-v_f[:,:,0], dim=2) 
    n_f = n_f / (torch.norm(n_f, dim=-1).unsqueeze(-1) + 1e-12)
    return n_f


def compute_vertex_normal_batched(v, f):
    """
    Compute unit vertex normals by averaging adjacent face normals.
    Input:
        v (B, Nv, 3)
        f (B, Nf, 3) or (Nf, 3) shared across the batch
    Output:
        n_v (B, Nv, 3)
    """
    face_normals = compute_face_normal_batched(v, f)
    if f.dim() == 2:
        f = f.unsqueeze(0).expand(v.shape[0], -1, -1)

    vertex_normals = []
    for b in range(v.shape[0]):
        v_normals = torch.zeros(v.shape[1], 3, device=v.device, dtype=v.dtype)
        v_normals.index_add_(0, f[b, :, 0], face_normals[b])
        v_normals.index_add_(0, f[b, :, 1], face_normals[b])
        v_normals.index_add_(0, f[b, :, 2], face_normals[b])
        vertex_normals.append(
            torch.nn.functional.normalize(v_normals, dim=-1, eps=1e-6)
        )
    return torch.stack(vertex_normals, dim=0)

def tensorboard_write_scalar(writer, loss_dict, epoch, train=True):
    for key, value in loss_dict.items():
        if train:
            writer.add_scalar(f'Train_Loss/{key}', value, epoch)
        else:
            writer.add_scalar(f'Val_Loss/{key}', value, epoch)


def edge_to_face(f):
    """find the adjacent two faces of each edge
    Input:
        f (B, Nf, 3)
    Output:
        e2f (B, |E|, 2)
    """
    edge = torch.cat([f[0,:,[0,1]],
                      f[0,:,[1,2]],
                      f[0,:,[2,0]]], axis=0)  # (2|E|, 2)
    nf = f.shape[1]
    # map the edge to its belonging face
    fid = torch.arange(nf).to(f.device)
    e2f = torch.cat([fid]*3)  # (2|E|, 2)

    edge = edge.cpu().numpy()
    # sort the edge such that v_i < v_j
    edge = np.sort(edge, axis=-1)
    # sort the edge to find the correspondence 
    # between e_ij and e_ji
    eid = np.lexsort((edge[:,1], edge[:,0]))  # (2|E|)

    # map edge to its adjacent two faces
    e2f = e2f[eid].reshape(-1,2)  # (|E|, 2)
    return e2f

def adjacency(f):
    """Compute the adjacency matrix given the mesh faces"""
    with torch.no_grad():
        nv = f.max().item()+1
        e = torch.cat([f[0,:,[0,1]],
                       f[0,:,[1,2]],
                       f[0,:,[2,0]]], dim=0).T
        # adjacency matrix
        adj_matrix = torch.sparse_coo_tensor(e, torch.ones_like(e[0]).float(),
                                    (nv, nv)).unsqueeze(0)
        # number of neighbors for each vertex
        adj_degree = torch.sparse.sum(adj_matrix, dim=-1).to_dense().unsqueeze(-1)
    return adj_matrix, adj_degree


from pytorch3d.structures import Meshes
from pytorch3d.ops import packed_to_padded
from DiffCurvature.ops.mesh_geometry import get_mean_curvature_vertices_packed

def calculate_mean_curvature(vertices, faces):
    """
    Calculates the mean curvature of each mesh.
    Args:
        vertices (torch.Tensor): Tensor of vertices of size (Batch, num_vertices, 3).
        faces (torch.Tensor): Tensor of faces of size (Batch, num_faces, 3).
    Returns:
        torch.Tensor: Mean curvature value of each mesh in the form (Batch, num_vertices, 1).
    """
    meshes = Meshes(verts=vertices, faces=faces)
    mean_curvature_packed = get_mean_curvature_vertices_packed(meshes)

    verts_first_idx = meshes.mesh_to_verts_packed_first_idx()
    num_verts = meshes.verts_padded().shape[1]
    mean_curvature_padded = packed_to_padded(mean_curvature_packed, verts_first_idx, num_verts)

    return mean_curvature_padded


def visualize_trajectory(directory, num_meshes, vertex_indices):
    """
    Visualize trajectories of multiple vertices across meshes.
    Also plots linear interpolation trajectories between first and last mesh.
    
    Args:
        directory: Directory containing the mesh files
        num_meshes: Number of meshes to load
        vertex_indices: List of vertex indices to track (e.g., [0, 100, 500])
    """
    mesh_names = ['intermediate_mesh_t' + str(i) + '.obj' for i in range(num_meshes)]
    mesh_files = [os.path.join(directory, name) for name in mesh_names]
    meshes = [trimesh.load(f) for f in mesh_files]

    # Ensure vertex_indices is a list
    if not isinstance(vertex_indices, list):
        vertex_indices = [vertex_indices]

    # Extract the vertex positions across all meshes for each vertex
    vertex_trajectories = {}
    for vertex_index in vertex_indices:
        vertex_trajectories[vertex_index] = np.array([mesh.vertices[vertex_index] for mesh in meshes])

    # Create linear interpolation between first and last mesh
    first_mesh = meshes[0]
    last_mesh = meshes[-1]
    linear_trajectories = {}
    
    for vertex_index in vertex_indices:
        first_pos = first_mesh.vertices[vertex_index]
        last_pos = last_mesh.vertices[vertex_index]
        # Create linear interpolation with same number of steps as actual meshes
        t_values = np.linspace(0, 1, len(meshes))
        linear_traj = np.array([first_pos + t * (last_pos - first_pos) for t in t_values])
        linear_trajectories[vertex_index] = linear_traj

    # Set seaborn style
    sns.set_style("whitegrid")
    
    # Create figure with 4 subplots (3D view + 3 orthogonal views)
    fig = plt.figure(figsize=(16, 12))

    # 3D view
    ax_3d = fig.add_subplot(2, 2, 1, projection='3d')

    # XY view (top view, looking down Z axis)
    ax_xy = fig.add_subplot(2, 2, 2)

    # XZ view (front view, looking down Y axis)
    ax_xz = fig.add_subplot(2, 2, 3)

    # YZ view (side view, looking down X axis)
    ax_yz = fig.add_subplot(2, 2, 4)

    # Define colors for different vertices using seaborn palette
    colors = sns.color_palette("husl", len(vertex_indices))

    # Function to update the plot for each frame
    def update(frame):
        # Clear all axes
        ax_3d.clear()
        ax_xy.clear()
        ax_xz.clear()
        ax_yz.clear()
        
        # Plot each vertex trajectory
        for idx, vertex_index in enumerate(vertex_indices):
            vertex_trajectory = vertex_trajectories[vertex_index]
            linear_trajectory = linear_trajectories[vertex_index]
            color = colors[idx]
            
            # 3D view - actual trajectory
            if frame > 0:
                ax_3d.plot(vertex_trajectory[:frame+1, 0], 
                        vertex_trajectory[:frame+1, 1], 
                        vertex_trajectory[:frame+1, 2], 
                        '-', color=color, linewidth=2, label=f'Vertex {vertex_index}')
            
            ax_3d.scatter(vertex_trajectory[frame, 0], 
                        vertex_trajectory[frame, 1], 
                        vertex_trajectory[frame, 2], 
                        c=[color], s=100, marker='o', edgecolors='black', linewidths=1.5)
            
            # 3D view - linear trajectory (dashed line)
            if frame > 0:
                ax_3d.plot(linear_trajectory[:frame+1, 0], 
                        linear_trajectory[:frame+1, 1], 
                        linear_trajectory[:frame+1, 2], 
                        '--', color=color, linewidth=1, alpha=0.5, label=f'Linear {vertex_index}')
            
            ax_3d.scatter(linear_trajectory[frame, 0], 
                        linear_trajectory[frame, 1], 
                        linear_trajectory[frame, 2], 
                        c=[color], s=100, marker='x', alpha=0.5, linewidths=2)
            
            # XY view (top view) - actual trajectory
            if frame > 0:
                ax_xy.plot(vertex_trajectory[:frame+1, 0], 
                        vertex_trajectory[:frame+1, 1], 
                        '-', color=color, linewidth=2)
            ax_xy.scatter(vertex_trajectory[frame, 0], 
                        vertex_trajectory[frame, 1], 
                        c=[color], s=100, marker='o', edgecolors='black', linewidths=1.5)
            
            # XY view - linear trajectory
            if frame > 0:
                ax_xy.plot(linear_trajectory[:frame+1, 0], 
                        linear_trajectory[:frame+1, 1], 
                        '--', color=color, linewidth=1, alpha=0.5)
            ax_xy.scatter(linear_trajectory[frame, 0], 
                        linear_trajectory[frame, 1], 
                        c=[color], s=100, marker='x', alpha=0.5, linewidths=2)
            
            # XZ view (front view) - actual trajectory
            if frame > 0:
                ax_xz.plot(vertex_trajectory[:frame+1, 0], 
                        vertex_trajectory[:frame+1, 2], 
                        '-', color=color, linewidth=2)
            ax_xz.scatter(vertex_trajectory[frame, 0], 
                        vertex_trajectory[frame, 2], 
                        c=[color], s=100, marker='o', edgecolors='black', linewidths=1.5)
            
            # XZ view - linear trajectory
            if frame > 0:
                ax_xz.plot(linear_trajectory[:frame+1, 0], 
                        linear_trajectory[:frame+1, 2], 
                        '--', color=color, linewidth=1, alpha=0.5)
            ax_xz.scatter(linear_trajectory[frame, 0], 
                        linear_trajectory[frame, 2], 
                        c=[color], s=100, marker='x', alpha=0.5, linewidths=2)
            
            # YZ view (side view) - actual trajectory
            if frame > 0:
                ax_yz.plot(vertex_trajectory[:frame+1, 1], 
                        vertex_trajectory[:frame+1, 2], 
                        '-', color=color, linewidth=2)
            ax_yz.scatter(vertex_trajectory[frame, 1], 
                        vertex_trajectory[frame, 2], 
                        c=[color], s=100, marker='o', edgecolors='black', linewidths=1.5)
            
            # YZ view - linear trajectory
            if frame > 0:
                ax_yz.plot(linear_trajectory[:frame+1, 1], 
                        linear_trajectory[:frame+1, 2], 
                        '--', color=color, linewidth=1, alpha=0.5)
            ax_yz.scatter(linear_trajectory[frame, 1], 
                        linear_trajectory[frame, 2], 
                        c=[color], s=100, marker='x', alpha=0.5, linewidths=2)
        
        # Set labels and titles for 3D view
        ax_3d.set_xlabel('X')
        ax_3d.set_ylabel('Y')
        ax_3d.set_zlabel('Z')
        ax_3d.set_title(f'3D View - Frame {frame}')
        ax_3d.legend()
        
        # Calculate global bounds across all vertices (both actual and linear)
        all_trajectories = np.concatenate([vertex_trajectories[v] for v in vertex_indices] + 
                                         [linear_trajectories[v] for v in vertex_indices], axis=0)
        ax_3d.set_xlim([all_trajectories[:, 0].min() - 0.1, all_trajectories[:, 0].max() + 0.1])
        ax_3d.set_ylim([all_trajectories[:, 1].min() - 0.1, all_trajectories[:, 1].max() + 0.1])
        ax_3d.set_zlim([all_trajectories[:, 2].min() - 0.1, all_trajectories[:, 2].max() + 0.1])
        
        # XY view (top view)
        ax_xy.set_xlabel('X')
        ax_xy.set_ylabel('Y')
        ax_xy.set_title('XY View (Top)')
        ax_xy.grid(True, alpha=0.3)
        ax_xy.set_xlim([all_trajectories[:, 0].min() - 0.1, all_trajectories[:, 0].max() + 0.1])
        ax_xy.set_ylim([all_trajectories[:, 1].min() - 0.1, all_trajectories[:, 1].max() + 0.1])
        ax_xy.set_aspect('equal', adjustable='box')
        
        # XZ view (front view)
        ax_xz.set_xlabel('X')
        ax_xz.set_ylabel('Z')
        ax_xz.set_title('XZ View (Front)')
        ax_xz.grid(True, alpha=0.3)
        ax_xz.set_xlim([all_trajectories[:, 0].min() - 0.1, all_trajectories[:, 0].max() + 0.1])
        ax_xz.set_ylim([all_trajectories[:, 2].min() - 0.1, all_trajectories[:, 2].max() + 0.1])
        ax_xz.set_aspect('equal', adjustable='box')
        
        # YZ view (side view)
        ax_yz.set_xlabel('Y')
        ax_yz.set_ylabel('Z')
        ax_yz.set_title('YZ View (Side)')
        ax_yz.grid(True, alpha=0.3)
        ax_yz.set_xlim([all_trajectories[:, 1].min() - 0.1, all_trajectories[:, 1].max() + 0.1])
        ax_yz.set_ylim([all_trajectories[:, 2].min() - 0.1, all_trajectories[:, 2].max() + 0.1])
        ax_yz.set_aspect('equal', adjustable='box')
        
        plt.tight_layout()

    # Create animation
    anim = FuncAnimation(fig, update, frames=len(meshes), interval=200, repeat=True)

    # Save as GIF
    writer = PillowWriter(fps=5)
    anim.save(os.path.join(directory, 'vertex_trajectory.gif'), writer=writer)

    print("GIF saved as 'vertex_trajectory.gif'")
    print(f"Tracked {len(vertex_indices)} vertices across {len(meshes)} meshes")
    print("Linear interpolation trajectories shown as dashed lines")


import subprocess
def save_distortion_maps(directory, num_meshes, log2 = True):
    """
    Save distortion maps for each mesh.
    Args:
        directory: Directory containing the mesh files
        num_meshes: Number of meshes to load
    """
    save_dir = os.path.join(directory, 'distortion_maps', 'input_to_intermediate', 'log2' if log2 else 'linear')
    os.makedirs(save_dir, exist_ok=True)
    save_dir_consecutive = os.path.join(directory, 'distortion_maps', 'consecutive', 'log2' if log2 else 'linear')
    os.makedirs(save_dir_consecutive, exist_ok=True)
    mesh_names = ['intermediate_mesh_t' + str(i) + '.surf.gii' for i in range(num_meshes)]
    mesh_files = [os.path.join(directory, name) for name in mesh_names]
    
    # save distortion maps from input to all intermediate shapes
    for i in range(1, num_meshes):
        if log2:
            command = f'wb_command -surface-distortion {mesh_files[0]} {mesh_files[i]} {os.path.join(save_dir, f"distortion_map_0-{i}.shape.gii")} -local-affine-method -log2'
        else:
            command = f'wb_command -surface-distortion {mesh_files[0]} {mesh_files[i]} {os.path.join(save_dir, f"distortion_map_0-{i}.shape.gii")} -local-affine-method'
        subprocess.run(command, shell=True)

    # save distortion maps between consecutive intermediate shapes
    for i in range(0, num_meshes-1):
        if log2:
            command = f'wb_command -surface-distortion {mesh_files[i]} {mesh_files[i+1]} {os.path.join(save_dir_consecutive, f"distortion_map_{i}-{i+1}.shape.gii")} -local-affine-method -log2'
        else:
            command = f'wb_command -surface-distortion {mesh_files[i]} {mesh_files[i+1]} {os.path.join(save_dir_consecutive, f"distortion_map_{i}-{i+1}.shape.gii")} -local-affine-method'
        subprocess.run(command, shell=True)

# calculate self intersection in intermediate meshes
def calculate_self_intersection(directory, num_meshes):
    import pymeshlab
    import csv
    
    mesh_names = ['intermediate_mesh_t' + str(i) + '.obj' for i in range(num_meshes)]
    mesh_files = [os.path.join(directory, name) for name in mesh_names]
    
    # Create directory for storing self-intersection data
    save_dir = os.path.join(directory, 'self_intersections')
    os.makedirs(save_dir, exist_ok=True)
    
    self_intersection_counts = []
    for i, mesh_file in enumerate(mesh_files):
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(mesh_file)
        
        # Compute self-intersecting faces
        ms.compute_selection_by_self_intersections_per_face()
        
        # Count selected (self-intersecting) faces
        num_self_intersecting = ms.current_mesh().selected_face_number()
        self_intersection_counts.append(num_self_intersecting)
        
        # Get face selection array
        face_selection = ms.current_mesh().face_selection_array()
        
        # Save self-intersecting face indices to CSV
        csv_file = os.path.join(save_dir, f'self_intersecting_faces_t{i}.csv')
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['face_index', 'is_self_intersecting'])
            for face_idx, is_intersecting in enumerate(face_selection):
                if is_intersecting:
                    writer.writerow([face_idx, 1])
        
        print(f"{os.path.basename(mesh_file)}: {num_self_intersecting} self-intersecting faces")
    
    # Save summary CSV
    summary_file = os.path.join(save_dir, 'self_intersection_summary.csv')
    with open(summary_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['mesh_index', 'mesh_name', 'num_self_intersecting_faces'])
        for i, (mesh_name, count) in enumerate(zip(mesh_names, self_intersection_counts)):
            writer.writerow([i, mesh_name, count])
    
# save curvature maps in intermediate meshes using calculate_mean_curvature and save as gifti files
import nibabel as nib
from nibabel.gifti.gifti import GiftiDataArray, GiftiImage, GiftiMetaData
def save_curvature_maps(directory, num_meshes):
    mesh_names = ['intermediate_mesh_t' + str(i) + '.obj' for i in range(num_meshes)]
    mesh_files = [os.path.join(directory, name) for name in mesh_names]
    for i in range(num_meshes):
        mesh = trimesh.load(mesh_files[i])
        vertices = torch.tensor(mesh.vertices, dtype=torch.float32).view(1, -1, 3).cuda()
        faces = torch.tensor(mesh.faces, dtype=torch.long).view(1, -1, 3).cuda()
        curvature = calculate_mean_curvature(vertices, faces)
        curvature_array = GiftiDataArray(data=curvature.cpu().squeeze().numpy().astype(np.float32),
        intent=11,
        datatype=16)
        curvature_gii = GiftiImage(darrays=[curvature_array])
        nib.save(curvature_gii, os.path.join(directory, f'curvature_t{i}.shape.gii'))


def plot_spectral_band_power(
    reference_band_power,
    relative_band_power,
    ages=None,
    save_path=None,
    ylabel='Relative band power',
    title='SPANGY relative band power',
):
    """Plot age vs SPANGY band power for predicted and reference spectra.

    Predicted ``relative_band_power`` has 7 columns (b0–b6). Reference
    ``reference_band_power`` has 5 columns (b2–b6). The same layout is used
    for absolute powers (``grouped_spectrum`` vs ``absolute_band_power``).
    Shared bands use the same color, predicted solid, reference dashed.
    If ``ages`` is longer than the reference (typical T=19 vs 18 template
    ages), the reference is aligned to the last 18 ages.
    """
    def _to_numpy(values):
        if torch.is_tensor(values):
            values = values.detach().cpu().numpy()
        return np.asarray(values, dtype=np.float64)

    pred = _to_numpy(relative_band_power)
    ref = _to_numpy(reference_band_power)
    # if pred.ndim != 2 or pred.shape[1] != 7:
        # raise ValueError(
            # f"predicted band power must have shape (T, 7) for bands b0–b6, got {pred.shape}"
        # )
    if ref.ndim != 2 or ref.shape[1] != 5:
        raise ValueError(
            f"reference band power must have shape (T_ref, 5) for bands b2–b6, got {ref.shape}"
        )

    n_pred = pred.shape[0]
    n_ref = ref.shape[0]
    if ages is None:
        pred_ages = np.arange(n_pred, dtype=np.float64)
    else:
        pred_ages = _to_numpy(ages).reshape(-1)
        if pred_ages.shape[0] != n_pred:
            raise ValueError(
                f"ages length {pred_ages.shape[0]} does not match predicted band power T={n_pred}"
            )
    # if n_ref > n_pred:
    #     raise ValueError(
    #         f"reference has {n_ref} ages but predicted band power has only {n_pred}"
    #     )
    # ref_ages = pred_ages[-n_ref:]

    # Reference row 0 matches the first state after the input mesh, which is
    # how the spectral loss compares the trajectory to the 18-age template.
    if n_pred > 1:
        ref_start = int(round(float(pred_ages[1])))
    else:
        ref_start = int(round(float(pred_ages[0]))) + 1
    ref_ages = np.arange(ref_start, ref_start + n_ref, dtype=np.float64)

    band_colors = {
        0: '#1f77b4',
        1: '#ff7f0e',
        2: '#2ca02c',
        3: '#d62728',
        4: '#9467bd',
        5: '#8c564b',
        6: '#e377c2',
    }

    sns.set_style('whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    for band_idx in range(7):
        ax.plot(
            pred_ages,
            pred[:, band_idx],
            color=band_colors[band_idx],
            linestyle='-',
            linewidth=2.0,
            label=f'pred b{band_idx}',
        )
    for col_idx, band_idx in enumerate(range(2, 7)):
        ax.plot(
            ref_ages,
            ref[:, col_idx],
            color=band_colors[band_idx],
            linestyle='--',
            linewidth=2.0,
            label=f'ref b{band_idx}',
        )

    ax.set_xlabel('Age (weeks)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig, ax


def save_growth_corrector_maps(
    growth_corrector,
    intermediate_meshes,
    directory,
    num_meshes,
    device='cuda:0',
    age_labels=None,
):
    """
    Save per-vertex growth corrector output as Gifti shape files (one per trajectory state).

    The growth corrector always uses the INPUT mesh coordinates
    (intermediate_meshes[0], i.e. the ODE start) at every trajectory state, with
    only the time conditioning varying across states — matching the training
    convention.

    Args:
        growth_corrector: trained GrowthCorrector module
        intermediate_meshes: [T, B, N, 3] from ODE integration
        directory: folder with intermediate_mesh_t*.obj (maps saved alongside)
        num_meshes: number of trajectory states T
        device: torch device
        age_labels: optional length-T list of ages for filenames (e.g. weeks)
    """
    import os

    growth_corrector.eval()
    os.makedirs(os.path.join(directory, 'growth_corrector_maps'), exist_ok=True)
    n_states = min(num_meshes, len(intermediate_meshes))
    euler_times = np.linspace(0, 1, n_states)
    input_positions = intermediate_meshes[0].to(device)

    with torch.no_grad():
        for i in range(n_states):
            step_t = float(euler_times[i])
            positions = input_positions
            vertex_corr = growth_corrector(positions, step_t)
            corr_np = vertex_corr.cpu().squeeze().numpy().astype(np.float32)
            if corr_np.ndim == 3 and corr_np.shape[0] == 1:
                corr_np = corr_np.squeeze(0)
            cortex_left_meta = GiftiMetaData({'AnatomicalStructurePrimary': 'CortexLeft'})
            if age_labels is not None:
                age = age_labels[i]
                age_tag = int(age) if float(age).is_integer() else f'{age:.2f}'
                age_suffix = f'_age{age_tag}'
            else:
                age_suffix = ''

            if corr_np.ndim == 2 and corr_np.shape[-1] == 2:
                for channel_idx, channel_name in enumerate(('a', 'b')):
                    channel_np = corr_np[:, channel_idx]
                    corr_array = GiftiDataArray(
                        data=channel_np,
                        intent=11,
                        datatype=16,
                        meta=cortex_left_meta,
                    )
                    corr_gii = GiftiImage(meta=cortex_left_meta, darrays=[corr_array])
                    out_name = f'growth_correction_{channel_name}_t{i}{age_suffix}.shape.gii'
                    nib.save(corr_gii, os.path.join(directory, 'growth_corrector_maps', out_name))
            else:
                if corr_np.ndim == 2:
                    corr_np = corr_np.squeeze(-1) if corr_np.shape[-1] == 1 else corr_np.squeeze(0)
                corr_array = GiftiDataArray(
                    data=corr_np,
                    intent=11,
                    datatype=16,
                    meta=cortex_left_meta,
                )
                corr_gii = GiftiImage(meta=cortex_left_meta, darrays=[corr_array])
                out_name = f'growth_correction_t{i}{age_suffix}.shape.gii'
                nib.save(corr_gii, os.path.join(directory, 'growth_corrector_maps', out_name))


