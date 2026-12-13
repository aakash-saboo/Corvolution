import os

import numpy as np
import pandas as pd
import torch
import trimesh
from torch.utils.data import Dataset

# Relative paths in the CSVs / config are resolved against the repository root, so
# the code works no matter which directory it is launched from.
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def resolve_path(path):
    """Return ``path`` unchanged if absolute, otherwise relative to the repository root."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


class Data(Dataset):
    """Longitudinal pairs of ico5 cortical surfaces (input age -> target age).

    Each sample is ``(input_dict, target_dict, faces)``:
      * ``input_dict``: ``vertices`` (Nv, 3), ``age``, ``subject_name`` and, when the
        CSV has ``midpoint`` / ``midpoint_ages`` columns, ``midpoint_vertices`` /
        ``midpoint_age`` (otherwise ``None``).
      * ``target_dict``: ``vertices``, ``age``, ``subject_name``.
      * ``faces``: (Nf, 3) triangles shared by every mesh.

    The per-subject meshes are read from ``<root>/<subject>/laplacian.pt``
    (only the ``vertices`` entry is used).

    ``dataset_args`` keys used here:
      * ``faces_mesh_path``: any ico5 mesh; only its triangles are used.
      * ``growth_factors_path``: ``.npy`` holding a dict ``age -> (num_faces, 2, 2)`` of
        per-year face growth factors ``Fg``.
      * ``overfit_csv_suffix``: selects ``data/overfit/<fold>_ico5_<suffix>.csv`` when
        ``overfit=True`` (``data/overfit/<fold>_ico5.csv`` if empty).
    With ``overfit=False`` the pairs are read from ``data/whole_dataset/<fold>_combined.csv``.
    """

    def __init__(self, root, folds, dataset_type='longitudinal', overfit=False, dataset_args=None):
        super().__init__()
        if dataset_type != 'longitudinal':
            raise ValueError(f"Dataset type {dataset_type!r} not supported (only 'longitudinal')")
        if not isinstance(folds, str):
            raise TypeError(f"folds must be a string such as 'train' or 'val', got {folds!r}")
        dataset_args = dataset_args or {}

        self.root = resolve_path(root)

        if overfit:
            csv_suffix = dataset_args.get('overfit_csv_suffix', '') or ''
            if csv_suffix:
                csv_path = os.path.join(REPO_ROOT, 'data', 'overfit', f'{folds}_ico5_{csv_suffix}.csv')
            else:
                csv_path = os.path.join(REPO_ROOT, 'data', 'overfit', f'{folds}_ico5.csv')
            print('Loading overfit csv path: ', csv_path)
        else:
            csv_path = os.path.join(REPO_ROOT, 'data', 'whole_dataset', f'{folds}_combined.csv')
        self.filenames = pd.read_csv(csv_path)

        self.input = self.filenames['ids']
        self.target = self.filenames['labels']
        self.subject_ids_source = self.filenames['subject_id_source']
        self.subject_ids_target = self.filenames['subject_id_target']
        self.input_ages = self.filenames['input_ages']
        self.target_ages = self.filenames['target_ages']

        self.faces = np.array(trimesh.load(resolve_path(dataset_args['faces_mesh_path'])).faces)

        # Prescribed per-year face growth factors: age -> (num_faces, 2, 2).
        self.Fg_dict = np.load(
            resolve_path(dataset_args['growth_factors_path']), allow_pickle=True
        ).item()
        # Cumulative (matrix) product of the per-year growth factors, computed ONCE.
        # Used by the 'input_to_intermediate' hyperelastic reference mode, where the
        # energy is measured between the input mesh and each intermediate mesh and
        # therefore needs the total growth from the input age up to each age.
        self.Fg_cumulative_dict = self._compute_cumulative_Fg(self.Fg_dict)

        self.has_midpoint = (
            'midpoint' in self.filenames.columns
            and 'midpoint_ages' in self.filenames.columns
        )
        if self.has_midpoint:
            self.midpoint = self.filenames['midpoint']
            self.midpoint_ages = self.filenames['midpoint_ages']

    @staticmethod
    def _compute_cumulative_Fg(Fg_dict):
        """Cumulative matrix product of per-year face growth factors.

        ``Fg_dict`` maps age -> per-face growth deformation gradient ``Fg(age)``
        of shape ``(num_faces, 2, 2)``, where ``Fg(age)`` is the growth from the
        previous age to ``age``. Sorting the ages ascending (a_1 < a_2 < ...),
        this returns ``Fg_cumulative_dict`` mapping each age to the cumulative
        growth from the input configuration (before the smallest age key) up to
        that age:

            Fg_cumulative(a_i) = Fg(a_i) @ Fg(a_{i-1}) @ ... @ Fg(a_1)

        i.e. the newest per-step growth is left-multiplied, matching the
        multiplicative decomposition F = F_elastic @ F_growth. Each entry has
        shape ``(num_faces, 2, 2)``. Assumes the smallest age key corresponds to
        the first growth step from the input mesh (true for the longitudinal
        pairs used here, where the Fg keys span input_age+1 .. target_age).
        """
        sorted_ages = sorted(Fg_dict.keys())
        Fg_cumulative_dict = {}
        cumulative = None
        for age in sorted_ages:
            Fg_age = np.asarray(Fg_dict[age], dtype=np.float64)  # (num_faces, 2, 2)
            if cumulative is None:
                cumulative = Fg_age.copy()
            else:
                # Left-multiply the newest growth onto the accumulated growth.
                cumulative = np.matmul(Fg_age, cumulative)
            Fg_cumulative_dict[age] = cumulative.copy()
        return Fg_cumulative_dict

    def _mesh_path(self, name):
        return os.path.join(self.root, name.replace('_ico5_mnialigned_left_white.pt', ''), 'laplacian.pt')

    def __getitem__(self, index):
        input_data = torch.load(self._mesh_path(self.input[index]))
        target_data = torch.load(self._mesh_path(self.target[index]))

        input_dict = {
            'vertices': input_data['vertices'].float(),
            'subject_name': self.subject_ids_source[index],
            'age': torch.tensor(self.input_ages[index]),
        }
        target_dict = {
            'vertices': target_data['vertices'].float(),
            'subject_name': self.subject_ids_target[index],
            'age': torch.tensor(self.target_ages[index]),
        }

        if self.has_midpoint and pd.notna(self.midpoint[index]):
            midpoint_data = torch.load(self._mesh_path(self.midpoint[index]))
            input_dict['midpoint_vertices'] = midpoint_data['vertices'].float()
            input_dict['midpoint_age'] = torch.tensor(int(self.midpoint_ages[index]))
        else:
            input_dict['midpoint_vertices'] = None
            input_dict['midpoint_age'] = None

        return input_dict, target_dict, self.faces

    def __len__(self):
        return len(self.filenames)
