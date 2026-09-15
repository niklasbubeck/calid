import regex as re
import glob
import nibabel as nib 
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import torch
import time
import os
from matplotlib import pyplot as plt
import numpy as np
from ..utils import *
import pandas as pd
import importlib

def get_seg_bounding_indices(segmentation_mask):
    """
    Get the minimum and maximum indices along each dimension where the segmentation mask has values >= 1.

    Parameters:
        segmentation_mask (numpy.ndarray): A 3D NumPy array with shape [x, y, z].

    Returns:
        tuple: (min_x, max_x, min_y, max_y, min_z, max_z)
               Returns None if no object classes are found.
    """
    # only works for 3D segmentation masks!
    assert segmentation_mask.ndim == 3, "Expected 3D segmentation mask."

    # Find the indices where the mask has values >= 1
    indices = np.where(segmentation_mask >= 1)
    
    if len(indices[0]) == 0:
        # No object classes found in the mask
        return None

    # Get min and max indices along each dimension
    min_x, max_x = indices[0].min(), indices[0].max()
    min_y, max_y = indices[1].min(), indices[1].max()
    min_z, max_z = indices[2].min(), indices[2].max()
    
    return min_x, max_x, min_y, max_y, min_z, max_z

def instantiate_from_config(config, *args, **kwargs):
    if not "target" in config:
        if config == '__is_first_stage__':
            return None
        elif config == "__is_unconditional__":
            return None
        raise KeyError("Expected key `target` to instantiate.")
    cls = get_obj_from_str(config["target"])
    return cls(*args, **config.get("params", dict()), **kwargs)

def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)

def get_torchvision_transforms(cfg):
    trfs = []
    for t in cfg:
        transform_cls = instantiate_from_config(t)
        trfs.append(transform_cls)
    trfs = transforms.Compose(trfs)

    return trfs

def extract_seven_concurrent_numbers(text):
    pattern = r'\b\d{7}\b'
    seven_numbers = re.findall(pattern, text)
    return seven_numbers[0]

def read_subject_numbers(file_path):
    try:
        with open(file_path, 'r') as file:
            subject_numbers = [line.strip() for line in file.readlines()]
            subject_numbers = [num for num in subject_numbers if num.isdigit() and len(num) == 7]
            return subject_numbers
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return []
    except Exception as e:
        print(f"Error: {e}")
        return []

def common_list(*args, **kwargs):
    """
    Find common values in any number of input lists passed as positional or keyword arguments.
    
    Args:
    *args: Positional arguments, each expected to be a list
    **kwargs: Keyword arguments where each value is a list to compare
    
    Returns:
    list: A list containing the common values across all input lists
    """
    # Combine all lists from both args and kwargs
    all_lists = list(args) + list(kwargs.values())

    if not all_lists:
        return []
    
    if len(all_lists) == 1:
        return all_lists[0]

    # Convert all lists to sets
    sets = [set(lst) for lst in all_lists]
    
    # Find the intersection of all sets
    common_set = sets[0].intersection(*sets[1:])
    
    # Convert the result back to a list
    common_list = list(common_set)
    
    return common_list

class UKBB_NIFTI_Loader(Dataset):
    def __init__(self, 
                 data_path,
                 sbj_include=None,
                 sbj_exclude=None,
                 file_names=['T1/T1_orig_defaced.nii.gz'], 
                 n_subjects=None,
                 normalize=False,
                 phenotypes=None,
                 phenotypes_file=None,
                 transforms=None,
                 ) -> None:

        self.root_dir = data_path
        self.files_dict = {file_name: [] for file_name in file_names}
        self.file_names = file_names
        self.transforms = get_torchvision_transforms(transforms) if transforms is not None else None
        self.phenotypes = phenotypes
        self.phenotypes_file = phenotypes_file
        self.normalize = normalize
        self.sbj_include = sbj_include
        self.sbj_exclude = sbj_exclude
        self.n_subjects = n_subjects

        subject_dict = {file_name: [] for file_name in file_names}

        # When subjects are known and given as file
        if sbj_include is not None and os.path.isfile(sbj_include):
            subjects = read_subject_numbers(sbj_include)
            # Make sure subjects are sorted
            subjects = sorted(subjects)
            for file_name in file_names:
                # Also sort the generated filenames
                filenames = [f'{self.root_dir}/{sub}/{file_name}' for sub in subjects]
                filenames = sorted(filenames)
                self.files_dict[file_name] += filenames

        # We track subjects for each file and take joint sets  
        else:
            subjects = os.listdir(self.root_dir)
            subjects = sorted(subjects)
            for subject in tqdm(subjects):
                if n_subjects is not None and len(subject_dict[file_names[0]]) >= n_subjects:
                    break
                for file_name in file_names:
                    if os.path.isfile(f'{self.root_dir}/{subject}/{file_name}'):
                        subject_dict[file_name] += [subject]

            # Sort each subject list before finding intersection for full determinism
            subject_dict = {k: sorted(v) for k,v in subject_dict.items()}
            common_sbj = common_list(**subject_dict)
            common_sbj = sorted(common_sbj)
            excluded_set = set(read_subject_numbers(sbj_exclude)) if sbj_exclude is not None and os.path.isfile(sbj_exclude) else set([])
            filtered_sbj = [sbj for sbj in common_sbj if sbj not in excluded_set]
            filtered_sbj = sorted(filtered_sbj)


            for file_name in file_names:
                filenames = [f'{self.root_dir}/{sub}/{file_name}' for sub in filtered_sbj]
                filenames = sorted(filenames)
                self.files_dict[file_name] += filenames

            assert len(self) > 0, f"No files found for {self.root_dir}!"
            print(f"Found {len(self)} files for {self.root_dir}")

        # sort the files_dict such that each key has the same sbj at the same position AND ensure all filenames are sorted
        self.files_dict = {k: sorted(v) for k, v in self.files_dict.items()}

        # If phenotypes are requested, restrict to subjects that have BOTH images and phenotype entries
        if self.phenotypes is not None:
            # Subjects implied by the image file paths
            img_subjects = sorted(
                {
                    extract_seven_concurrent_numbers(path)
                    for path in self.files_dict[self.file_names[0]]
                }
            )

            # Load phenotype table and keep only subjects that appear in the image set
            self.phenotype_df = pd.read_csv(self.phenotypes_file, sep=',')
            self.phenotype_df['eid'] = self.phenotype_df['eid'].astype(str)
            self.phenotype_df = self.phenotype_df[self.phenotype_df['eid'].isin(img_subjects)]
            self.phenotype_df = self.phenotype_df.set_index('eid')
            self.phenotype_df = self.phenotype_df[self.phenotypes]

            # Now filter image file lists to only subjects that have phenotypes and not NaN values

            # valid_subjects: subjects with phenotype entries (including NaN)
            # nan_filter: mask for subjects whose *all* requested phenotypes are NOT NaN

            # First, filter out rows with any NaN phenotype value (across relevant columns)
            non_nan_mask = ~self.phenotype_df.isnull().any(axis=1)
            filtered_phenotype_df = self.phenotype_df[non_nan_mask]
            valid_subjects = set(filtered_phenotype_df.index.tolist())

            original_img_subjects = [
                extract_seven_concurrent_numbers(path)
                for path in self.files_dict[self.file_names[0]]
            ]
            original_img_subjects_set = set(original_img_subjects)
            print(f"[INFO] Total img subjects: {len(original_img_subjects_set)}")
            filtered_out = original_img_subjects_set - valid_subjects
            print(f"[INFO] Filtered out subjects (missing/NaN phenotypes): {len(filtered_out)}")
            for file_name in self.file_names:
                new_list = []
                for path in self.files_dict[file_name]:
                    sbj = extract_seven_concurrent_numbers(path)
                    if sbj in valid_subjects:
                        new_list.append(path)
                new_list = sorted(new_list)
                self.files_dict[file_name] = new_list

            assert len(self) > 0, f"No subjects with both images and valid (non-NaN) phenotypes for {self.root_dir}!"


    def __len__(self):
        return self.files_dict[self.file_names[0]].__len__()
    
    def __getitem__(self, idx):
        
        volumes = {}
        subject = None

        for file_name in self.file_names:
            file_path = self.files_dict[file_name][idx]
            
            # Extract subject ID if not already done
            if subject is None:
                subject = extract_seven_concurrent_numbers(file_path)
            
            # Load the volume using nibabel
            try: 
                nifti_img = nib.load(file_path)
            except FileNotFoundError:
                print("couldnt find file for : ", subject)

                return None
            volume = torch.tensor(nifti_img.get_fdata()).float()
            if self.transf is not None:
                volume = self.transf(volume.unsqueeze(0))


            # # Add to volumes dictionary
            volumes[file_name] = volume

        # Create the return dictionary
        return dict(
            sbj = torch.tensor(int(subject)),
            volume = volumes[self.file_names[0]],
        )

class UKBB_NIFTI_Loader_Cardiac(UKBB_NIFTI_Loader):
    def __getitem__(self, idx):
        volumes = {}
        subject = None

        for file_name in self.file_names:
            file_path = self.files_dict[file_name][idx]
            
            # Extract subject ID if not already done
            if subject is None:
                subject = extract_seven_concurrent_numbers(file_path)
            
            # Load the volume using nibabel
            try: 
                nifti_img = nib.load(file_path)
            except FileNotFoundError:
                print("couldnt find file for : ", subject)
                return None

            volume = torch.tensor(nifti_img.get_fdata()).permute(2, 0, 1) # s, h ,w
            if self.normalize:
                volume = volume * 2 - 1
            
            if self.transforms is not None:
                volume = self.transforms(volume)

            shape = volume.shape
            # Take the center 9 slices along the first dimension (s dimension)
            if shape[0] >= 9:
                center = shape[0] // 2
                start_idx = max(center - 4, 0)
                end_idx = start_idx + 9
                # Ensure we do not go out of bounds
                if end_idx > shape[0]:
                    end_idx = shape[0]
                    start_idx = end_idx - 9
                volume = volume[start_idx:end_idx]
            else:
                # If less than 9 slices, just keep as is (or pad if desired)
                print(f"Less than 9 slices for subject {subject}")
                return None

            # Add to volumes dictionary
            volumes[file_name] = volume

        # Create the return dictionary
        # Use a Python scalar / string key for phenotype_df lookup
        phenos = torch.tensor(self.phenotype_df.loc[str(subject)].values) if self.phenotypes is not None else torch.tensor([0])

        torch_sbj = torch.tensor(int(subject))
        result = {
            'subject': torch_sbj,
            **volumes,
            'phenotypes': phenos,
        }

        return result


class UKBB_NIFTI_Loader_Cardiac_4D(UKBB_NIFTI_Loader):
    def __init__(self, num_time=32, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_time = num_time


    def __getitem__(self, idx):
        volumes = {}
        subject = None

        for file_name in self.file_names:
            file_path = self.files_dict[file_name][idx]
            
            # Extract subject ID if not already done
            if subject is None:
                subject = extract_seven_concurrent_numbers(file_path)
            
            # Load the volume using nibabel
            try: 
                nifti_img = nib.load(file_path)
            except FileNotFoundError:
                print("couldnt find file for : ", subject)
                return None

            volume = torch.tensor(nifti_img.get_fdata()).permute(2, 3, 0, 1) #  s, t, h ,w
            indices = torch.linspace(0, 49, self.num_time, dtype=torch.int)
            volume = volume[:, indices, ...]
            

            if self.normalize:
                volume = volume * 2 - 1
            
            if self.transforms is not None:
                volume = self.transforms(volume)

            shape = volume.shape
            # Take the center 9 slices along the first dimension (s dimension)
            if shape[0] >= 9:
                center = shape[0] // 2
                start_idx = max(center - 4, 0)
                end_idx = start_idx + 9
                # Ensure we do not go out of bounds
                if end_idx > shape[0]:
                    end_idx = shape[0]
                    start_idx = end_idx - 9
                volume = volume[start_idx:end_idx]
            else:
                # If less than 9 slices, just keep as is (or pad if desired)
                print(f"Less than 9 slices for subject {subject}")
                return None

            # Add to volumes dictionary
            volumes[file_name] = volume

        # Create the return dictionary
        # Use a Python scalar / string key for phenotype_df lookup
        phenos = torch.tensor(self.phenotype_df.loc[str(subject)].values) if self.phenotypes is not None else torch.tensor([0])

        torch_sbj = torch.tensor(int(subject))
        result = {
            'subject': torch_sbj,
            **volumes,
            'phenotypes': phenos,
        }

        return result


class UKBB_NIFTI_Loader_WholeBody(UKBB_NIFTI_Loader):
    def __init__(self, img_path, seg_path, modality, img_downsample_factor=1, sbj_list=None, *args, **kwargs) -> None:

        self.root_dir = img_path
        self.seg_dir = seg_path
        self.modality = modality
        self.img_downsample_factor = img_downsample_factor

        # When subjects are known and given as file
        if sbj_list is not None and os.path.isfile(sbj_list):
            self.subjects = read_subject_numbers(sbj_list)

        else:
            subjects = os.listdir(self.seg_dir) # We use the segmentation directory to get the subjects
            cut = 1000000
            self.subjects = subjects[:cut]

            with open("./data_module/wholebody_sbj.txt", 'w') as f:
                for item in tqdm(self.subjects):
                    f.write(str(item) + '\n')

    def __len__(self):
        return len(self.subjects)
    
    def __getitem__(self, idx):
        subject = self.subjects[idx]
        img_path = f'{self.root_dir}/{subject}/{self.modality[:3]}.nii.gz'
        seg_path = f'{self.seg_dir}/{subject}/{subject}_total_part-{self.modality}_seg.nii.gz'

        # Load the volume using nibabel
        try: 
            nifti_img = nib.load(img_path)
        except Exception as e:
            print("File not found for: ", subject)
            with open("./data_module/exclude_sbj.txt", 'w') as f:
                f.write(str(subject) + '\n')
            return None
        
        volume = torch.tensor(nifti_img.get_fdata())

        try: 
            nifti_seg = nib.load(seg_path)
        except Exception as e:
            print("File not found for: ", subject)
            with open("./data_module/exclude_sbj.txt", 'w') as f:
                f.write(str(subject) + '\n')
            return None

        seg = torch.tensor(nifti_seg.get_fdata())

        assert volume.shape == seg.shape, f"Volume and segmentation shape mismatch: {volume.shape} != {seg.shape}"
        # Size has to be 224*168*363
        if volume.shape != (224, 168, 363):
            print(f"Shape {volume.shape} for subject {subject}")
            return None
        
        min_x, max_x, min_y, max_y, min_z, max_z = get_seg_bounding_indices(seg)
        
        volume[:, max_y:, :] = 0
        volume = volume[:, min_y:, :]
        
        # pad volume to 224*160*368
        pad_size_y = 160 - volume.shape[1] 
        if pad_size_y < 0:
            print(f"Padding size y is negative: {pad_size_y}")
            return None    

        volume = np.pad(volume, ((0, 0), (0, pad_size_y), (0, 5)), mode='constant', constant_values=0)   
        
        # normalize volume
        volume = (volume - volume.min()) / (volume.max() - volume.min())
        volume = torch.tensor(np.transpose(volume, (2, 0, 1)))
        # downsample the volume
        if self.img_downsample_factor != 1:
            volume = torch.functional.F.interpolate(volume.unsqueeze(0).unsqueeze(0), scale_factor=self.img_downsample_factor, mode='trilinear', align_corners=True).squeeze()
         
        # Create the return dictionary
        result = {
            'subject': torch.tensor(int(subject)),
            'volume': volume,
        }

        return result
    
class MedMAE(Dataset):
    def __init__(self, 
                 data_path,
                 normalize=True,
                 three_channel=True,
                 file_name='processed_seg_allax.npz',
                 slice_idx="rand",
                 time_idx="rand", 
                 three_d=False, 
                 num_time=32,
                 sbj_file=None, 
                 transforms=None,
                 mode="train",
                 offset_prev=1,
                 offset_next=1,
                 ) -> None:
        """
        Constructor Method
        """
        self.root_dir = data_path
        self.transforms = get_torchvision_transforms(transforms)
        self.normalize = normalize
        self.three_channel = three_channel
        self.slice_idx = slice_idx
        self.time_idx = time_idx
        self.three_d = three_d
        self.num_time = num_time
        self.mode = mode
        self.offset_prev = offset_prev
        self.offset_next = offset_next
        self.fnames = []
        

        if sbj_file is not None and os.path.isfile(sbj_file):
            subjects = self.read_subject_numbers(sbj_file)
            self.fnames = [f'{self.root_dir}/{sub}/{file_name}' for sub in subjects]

        # have to search for the right files, because not every subject folder has them 
        else: 
            subjects = os.listdir(self.root_dir)
            for subject in tqdm(subjects):
                try:
                    self.fnames += glob.glob(f'{self.root_dir}/{subject}/{file_name}', recursive=True) 
                except:
                    ImportError('No data found in the given path')
            

        self.fnames = sorted(self.fnames)


    def extract_seven_concurrent_numbers(self, text):
        pattern = r'\b\d{7}\b'
        seven_numbers = re.findall(pattern, text)
        return seven_numbers[0]

    def common_subjects(self, la_subjects, sa_subjects):
        # Convert both lists to sets
        la_set = set(la_subjects)
        sa_set = set(sa_subjects)
        
        # Find the common subjects using set intersection
        common_subjects_set = la_set.intersection(sa_set)
        
        # Convert the result back to a list
        common_subjects_list = list(common_subjects_set)
    
        return common_subjects_list

    def read_subject_numbers(self, file_path):
        try:
            with open(file_path, 'r') as file:
                subject_numbers = [line.strip() for line in file.readlines()]
                subject_numbers = [num for num in subject_numbers if num.isdigit() and len(num) == 7]
                return subject_numbers
        except FileNotFoundError:
            print(f"Error: File '{file_path}' not found.")
            return []
        except Exception as e:
            print(f"Error: {e}")
            return []

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        start_time = time.time()
        fnames = self.fnames[idx]
        subjects = torch.tensor(int(self.extract_seven_concurrent_numbers(fnames)))
        process_npy = np.load(fnames, allow_pickle=True, mmap_mode='r')

        # Load data, because of mmap only sax and seg_sax get loaded here. Not the LA stuff
        sa = torch.tensor(process_npy['sax']).permute(2, 3, 0, 1) # [S, T, H, W]
        sa_seg = torch.tensor(process_npy['seg_sax']).permute(2, 3, 0, 1) # [S, T, H, W]

        sa = normalize_image_with_mean_lv_value(sa)
        #range it [-1,1]
        if self.normalize:
            sa = sa * 2 - 1

        if self.transforms is not None:
            temp = torch.cat([sa, sa_seg], dim=0)
            temp = self.transforms(temp)
            sa, sa_seg = torch.chunk(temp, 2) #[S, T, H, W]

        sa, sa_seg = sa.unsqueeze(0), sa_seg.unsqueeze(0)
        prev_slice=torch.tensor([0]).unsqueeze(0).unsqueeze(0)
        next_slice=torch.tensor([0]).unsqueeze(0).unsqueeze(0)
        slice_idx = torch.tensor([0])
        if self.mode != "infer":
            if self.slice_idx == "rand":
                slice_idx = torch.randint(self.offset_prev, sa.shape[1] - self.offset_next, (1,)).item()
            else:
                slice_idx = self.slice_idx

            prev, next = slice_idx-self.offset_prev, slice_idx+self.offset_next

            prev_slice = sa[:, prev, ...]
            next_slice = sa[:, next, ...]

            sa = sa[:, slice_idx, ...]
            sa_seg = sa_seg[:, slice_idx, ...]
            # give back 2d data
            if not self.three_d:

                if self.time_idx == "rand":
                    time_idx = torch.randint(0, sa.shape[1] - 1, (1,)).item()
                elif isinstance(self.time_idx, list):
                    time_idx = random.choice(self.time_idx)
                else: 
                    time_idx = self.time_idx


                prev_slice = prev_slice[:, time_idx, ...]
                next_slice = next_slice[:, time_idx, ...]

                sa = sa[:, time_idx, ...]
                sa_seg = sa_seg[:, time_idx, ...]
            # give back certain amount of frames 
            else: 
                if isinstance(self.time_idx, list):
                    indices = torch.tensor(self.time_idx, dtype=torch.int)
                else:
                    indices = torch.linspace(0, 49, self.num_time, dtype=torch.int)
                prev_slice = prev_slice[:, indices, ...]
                next_slice = next_slice[:, indices, ...]
                sa = sa[:, indices, ...]
                sa_seg = sa_seg[:, indices,...]

                
        if self.three_channel:
            sa = torch.repeat_interleave(sa, 3, dim=0)
            prev_slice = torch.repeat_interleave(prev_slice, 3, dim=0)
            next_slice = torch.repeat_interleave(next_slice, 3, dim=0)
        # print("getItem: ", time.time()-start_time)
        return {'sa': sa,
                'sa_seg': sa_seg,
                'slice_cond': torch.stack([prev_slice, next_slice], dim=1),
                'prev_slice': prev_slice, 
                'next_slice': next_slice, 
                'text_embed': "", 
                'sbj': subjects, 
                'fname': fnames, 
                'index': idx, 
                "slice_nr": slice_idx,
                }
        



class UKBB_NIFTI_cardiac(Dataset):
    def __init__(self, 
                 data_path,
                 normalize=True,
                 three_channel=True,
                 slice_idx="rand",
                 time_idx="rand", 
                 three_d=False, 
                 num_time=32,
                 sbj_file=None, 
                 transf=None,
                 mode="train",
                 ) -> None:
        """
        Constructor Method
        """
        self.root_dir = data_path
        self.normalize = normalize
        self.three_channel = three_channel
        self.slice_idx = slice_idx
        self.time_idx = time_idx
        self.three_d = three_d
        self.time_num = num_time
        self.mode = mode


        # Not every subject has all views, so only subjects with all required files are kept.
        if sbj_file is not None and os.path.isfile(sbj_file):
            subjects = self.read_subject_numbers(sbj_file)
        else:
            subjects = sorted(os.listdir(self.root_dir))
        files = ["sa.nii.gz", "seg_sa_ED.nii.gz", "la_2ch.nii.gz", "la_3ch.nii.gz", "la_4ch.nii.gz"]  # LAX: first (ED) frame is used
        subjects = [sub for sub in subjects if all(os.path.isfile(f"{self.root_dir}/{sub}/{f}") for f in files)]
        self.fnames, self.segnames, self.ch2names, self.ch3names, self.ch4names = (
            [f"{self.root_dir}/{sub}/{f}" for sub in subjects] for f in files)

    def extract_seven_concurrent_numbers(self, text):
        pattern = r'\b\d{7}\b'
        seven_numbers = re.findall(pattern, text)
        return seven_numbers[0]

    def common_subjects(self, la_subjects, sa_subjects):
        # Convert both lists to sets
        la_set = set(la_subjects)
        sa_set = set(sa_subjects)
        
        # Find the common subjects using set intersection
        common_subjects_set = la_set.intersection(sa_set)
        
        # Convert the result back to a list
        common_subjects_list = list(common_subjects_set)
    
        return common_subjects_list

    def estimate_normal_vector(self, points):
        """
        Estimate the normal vector to a set of points in 3D space using PCA.
        
        Parameters:
        points (numpy.ndarray): A 2D array of shape (N, 3), where N is the number of points.
        
        Returns:
        numpy.ndarray: The estimated normal vector.
        """
        # Center the points by subtracting the mean
        points_centered = points - np.mean(points, axis=0)
        
        # Compute the covariance matrix
        covariance_matrix = np.cov(points_centered, rowvar=False)

        # Perform eigen decomposition
        eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)
        
        # The normal vector is the eigenvector corresponding to the smallest eigenvalue
        normal_vector = eigenvectors[:, np.argmin(eigenvalues)]
        
        # Normalize the normal vector
        normal_vector = normal_vector / np.linalg.norm(normal_vector)
        
        return normal_vector

    def read_subject_numbers(self, file_path):
        try:
            with open(file_path, 'r') as file:
                subject_numbers = [line.strip() for line in file.readlines()]
                subject_numbers = [num for num in subject_numbers if num.isdigit() and len(num) == 7]
                return subject_numbers
        except FileNotFoundError:
            print(f"Error: File '{file_path}' not found.")
            return []
        except Exception as e:
            print(f"Error: {e}")
            return []

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        start_time = time.time()
        fnames = self.fnames[idx]
        segnames = self.segnames[idx]
        subjects = torch.tensor(int(self.extract_seven_concurrent_numbers(fnames)))

        sa_nii = nib.load(fnames)
        sa_affine = torch.tensor(sa_nii.affine)
        seg_sa_nii = nib.load(segnames)

        sa = torch.tensor(sa_nii.dataobj[:]).permute(2, 3, 0, 1) # [S, T, H, W]
        sa_seg = torch.tensor(seg_sa_nii.dataobj[:]).permute(2, 3, 0, 1) # [S, T, H, W]

        sa = normalize_image_with_mean_lv_value(sa)

        if self.normalize:
            sa = sa * 2 - 1

        # custom crop 
        h1, w1, h2, w2 = get_2D_slice_bbox_with_fixed_size(segnames) # [h1, w1, h2, w2]
        sa = sa[:, :, h1:h2, w1:w2]
        sa_seg = sa_seg[:, :, h1:h2, w1:w2]

        # build meshgrid [h, w, s, t]
        cropped = [( h1, w1, 0), (h2, w2, sa.shape[0])]
        ranges = [torch.arange(start, stop, dtype=torch.float) for start, stop in zip(cropped[0], cropped[1])]
        sa_coords = torch.meshgrid(*ranges, indexing='ij')
        sa_coords = torch.stack(sa_coords, -1)

            
        # adapt the sa_coords (time not needed and repetitive) [4, 10, 50, 128, 128]

        sa_coords_ = sa_coords.reshape(-1, 3)

        sa, sa_seg = sa.unsqueeze(0), sa_seg.unsqueeze(0)
        prev_slice=torch.tensor([0])
        next_slice=torch.tensor([0])
        slice_idx = torch.tensor([0])
        if self.mode != "infer":
            if self.slice_idx == "rand":
                slice_idx = torch.randint(1, sa.shape[1] - 2, (1,)).item()
            else:
                slice_idx = self.slice_idx

            prev, next = slice_idx-1, slice_idx+1

            prev_slice = sa[:, prev, ...]
            next_slice = sa[:, next, ...]

            sa = sa[:, slice_idx, ...]
            sa_seg = sa_seg[:, slice_idx, ...]
            # give back 2d data
            if not self.three_d:

                if self.time_idx == "rand":
                    time_idx = torch.randint(0, sa.shape[1] - 1, (1,)).item()
                else: 
                    time_idx = self.time_idx


                prev_slice = prev_slice[:, time_idx, ...]
                next_slice = next_slice[:, time_idx, ...]

                sa = sa[:, time_idx, ...]
                sa_seg = sa_seg[:, time_idx, ...]
            # give back certain amount of frames 
            else: 
                indices = torch.linspace(0, 49, self.num_time, dtype=torch.int)
                prev_slice = prev_slice[:, indices, ...]
                next_slice = next_slice[:, indices, ...]
                sa = sa[:, indices, ...]
                sa_seg = sa_seg[:, indices,...]

        slice_coords = sa_coords_[sa_coords_[:,2] == slice_idx]
        slice_coords_aug_ = torch.concatenate((slice_coords, torch.ones_like(slice_coords[..., :1])), axis=-1)
        slice_w_coords_aug_ = (sa_affine.type(torch.float) @ slice_coords_aug_.T).T
        slice_w_coords_ = slice_w_coords_aug_[..., :3]

        slice_normal = torch.tensor(self.estimate_normal_vector(slice_w_coords_.numpy()))
        slice_pos = slice_w_coords_.mean(axis=0)
        slice_pos_ori = torch.cat([slice_pos, slice_normal], axis=0).type(torch.float)

        if self.three_channel:
            sa = torch.repeat_interleave(sa, 3, dim=0)
            prev_slice = torch.repeat_interleave(prev_slice, 3, dim=0)
            next_slice = torch.repeat_interleave(next_slice, 3, dim=0)
        # print("getItem: ", time.time()-start_time)
        return {'sa': sa, 'sa_seg': sa_seg, 'prev_slice': prev_slice, 'next_slice': next_slice, 'text_embed': slice_pos_ori, 'sbj': subjects, 'fname': fnames, 'index': idx, "slice_nr": slice_idx}


class UKBB_NIFTI_cardiac_subject(UKBB_NIFTI_cardiac):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    @staticmethod
    def load_first_lax_frame(path):
        """First (end-diastolic) frame of a LAX image as [H, W]; works for single-frame and cine files."""
        nii = nib.load(path)
        data = nii.get_fdata()
        return torch.tensor(data.reshape(*data.shape[:2], -1)[..., 0]), torch.tensor(nii.affine)

    def __getitem__(self, idx):
        subjects = torch.tensor(int(self.extract_seven_concurrent_numbers(self.fnames[idx])))
        sa_nii = nib.load(self.fnames[idx])
        sa_affine = torch.tensor(sa_nii.affine, dtype=torch.float)
        sa_zoom = torch.tensor(np.diag(sa_nii.header.get_zooms()[:3]), dtype=torch.float)

        la2, la2_affine = self.load_first_lax_frame(self.ch2names[idx])
        la3, la3_affine = self.load_first_lax_frame(self.ch3names[idx])
        la4, la4_affine = self.load_first_lax_frame(self.ch4names[idx])

        sa = torch.tensor(sa_nii.dataobj[:])

        sa = normalize_image_with_mean_lv_value(sa)
        la2 = normalize_image_with_mean_lv_value(la2)
        la3 = normalize_image_with_mean_lv_value(la3)
        la4 = normalize_image_with_mean_lv_value(la4)

        sa = sa * 2 - 1
        la2 = la2 * 2 - 1
        la3 = la3 * 2 - 1
        la4 = la4 * 2 - 1

        t = 0  # first cardiac frame
        # custom crop 
        h1, w1, h2, w2 = get_2D_slice_bbox_with_fixed_size(self.segnames[idx])
        cropped = torch.tensor([h1, w1, h2, w2]).float()
        sa = sa[h1:h2, w1:w2, :, t].unsqueeze(0)
        sa = torch.repeat_interleave(sa, 3, dim=0).permute(0,3,1,2)
        return {"sa": sa, "sa_affine": sa_affine, "sa_zoom": sa_zoom, "la2": la2, "la2_affine": la2_affine, "la3": la3, "la3_affine": la3_affine, "la4": la4, "la4_affine": la4_affine,"cropped": cropped, "sbj": subjects}

