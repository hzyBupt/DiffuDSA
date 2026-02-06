from io import BytesIO
import lmdb
from PIL import Image
from torch.utils.data import Dataset
import random
import torch
from torchvision import transforms
from .sr_util import get_paths_from_images, get_paths_from_motion_images, transform_augment


# class LDFDCT(Dataset):
#     def __init__(self, dataroot, img_size, split='train', data_len=-1):
#         self.img_size = img_size
#         self.data_len = data_len
#         self.split = split
#         self.img_fd_path = get_paths_from_motion_images(dataroot)
#         self.data_len = len(self.img_fd_path)

#     def __len__(self):
#         return self.data_len

#     def __getitem__(self, index):
#         img_FD = None

#         base_name = None

#         base_name = self.img_fd_path[index].split('/')[-1]
#         case_name = base_name
        
#         img_FD = Image.open(self.img_fd_path[index]).convert("L")
#         img_FD = img_FD.resize((800, 800))

#         [img_FD] = transform_augment(
#             [img_FD], split=self.split, min_max=(-1, 1))

#         return {'FD': img_FD, 'case_name': case_name}
    
# class LDFDCT(Dataset):
#     def __init__(self, dataroot, img_size, split='train', data_len=-1):
#         self.img_size = img_size
#         self.data_len = data_len
#         self.split = split
#         self.img_ld_path, self.img_fd_path = get_paths_from_images(dataroot)
#         self.data_len = len(self.img_ld_path)

#     def __len__(self):
#         return self.data_len

#     def __getitem__(self, index):
#         img_FD = None
#         img_LD = None
#         base_name = None
        
#         base_name = self.img_ld_path[index].split('/')[-1]
#         case_name = base_name.split('_')[0]
        
#         img_LD = Image.open(self.img_ld_path[index]).convert("L")
#         img_FD = Image.open(self.img_fd_path[index]).convert("L")
#         img_LD = img_LD.resize((self.img_size, self.img_size))
#         img_FD = img_FD.resize((self.img_size, self.img_size))

#         [img_LD, img_FD] = transform_augment(
#             [img_LD, img_FD], split=self.split, min_max=(-1, 1))

#         return {'FD': img_FD, 'LD': img_LD, 'case_name': case_name}


class LDFDCT(Dataset):
    def __init__(self, dataroot, img_size, split='train', data_len=-1, metric='all'):
        self.img_size = img_size
        self.data_len = data_len
        self.split = split
        self.metric = metric  # 新增 metric 控制返回内容
        # metric=None 时不强制要求 FD 和 GT
        require_fd = metric is not None
        self.img_ld_path, self.img_fd_path, self.img_gt_path = get_paths_from_images(dataroot, require_fd=require_fd, metric=metric)
        self.data_len = len(self.img_ld_path)

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):
        base_name = self.img_ld_path[index].split('/')[-1]
        # case_name = base_name.split('_')[0]
        case_name = base_name.rsplit("_", 1)[0]
        

        # metric=None 时，用 LD 替代 FD
        img_LD = Image.open(self.img_ld_path[index]).convert("L")
        img_LD = img_LD.resize((self.img_size, self.img_size))

        if self.metric is not None:
            # 需要计算指标，返回完整数据
            img_FD = Image.open(self.img_fd_path[index]).convert("L")
            img_GT = Image.open(self.img_gt_path[index]).convert("L")

            img_FD = img_FD.resize((self.img_size, self.img_size))
            img_GT = img_GT.resize((self.img_size, self.img_size))

            # transform & augment
            [img_LD, img_FD] = transform_augment([img_LD, img_FD], split=self.split, min_max=(-1, 1))
            img_GT = transforms.ToTensor()(img_GT)
            img_GT = (img_GT > 0.5).float()

            return {'FD': img_FD, 'LD': img_LD, 'GT': img_GT, 'case_name': case_name}
        else:
            # metric=None，仅返回 FD 和 case_name，FD 用 LD 代替
            img_FD = transform_augment([img_LD], split=self.split, min_max=(-1, 1))[0]
            return {'FD': img_FD, 'case_name': case_name}