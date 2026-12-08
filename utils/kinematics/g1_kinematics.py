import torch
import torch._functorch.config
from .g1_fk_optimized import G1FKFast
from utils.math import roll_pitch_to_matrix
import os
import pytorch_kinematics as pk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# 禁用 Donated Buffer 以支持 create_graph=True (用于 RL 训练)
torch._functorch.config.donated_buffer = False

class G1Kinematics:
    """
    针对 Unitree G1 的高性能运动学计算器。
    支持：
    1. 29个可动关节的 FK 计算。
    2. 全局坐标系转换（包含 Root Roll/Pitch 以及 Root Height）。
    3. 位置 (MSE) 和 旋转 (Geodesic) Loss 计算。
    """
    
    DEFAULT_QPOS = torch.tensor([
        0, 0, 0.8,
        1, 0, 0, 0,
        -0.1, 0, 0, 0.3, -0.2, 0,
        -0.1, 0, 0, 0.3, -0.2, 0,
        0, 0, 0,
        0.2, 0.3, 0, 1.28, 0, 0, 0,
        0.2, -0.3, 0, 1.28, 0, 0, 0,
    ], dtype=torch.float32)

    # MJCF 模型中 pelvis 的默认 Z 偏置
    ROOT_POS_DEFAULT_Z = 0.793

    def __init__(self, target_frame_names,
                 urdf_path="storage/assets/unitree_g1/g1_mjx_track.xml", 
                 device="cuda", dtype=torch.float32):
        self.device = device
        self.dtype = dtype
        
        # 1. 加载优化后的底层求解器
        self.fk_solver = G1FKFast(device=device, dtype=dtype)
        
        # 2. 为了建立关节与 Link 的映射，我们需要临时加载一次 Chain (仅在初始化时)
        with open(urdf_path, 'r') as f:
            xml_data = f.read()
            
        assets = {}
        assets_dir = os.path.join(os.path.dirname(urdf_path), "assets")
        if os.path.exists(assets_dir):
            for filename in os.listdir(assets_dir):
                file_path = os.path.join(assets_dir, filename)
                if os.path.isfile(file_path):
                    with open(file_path, 'rb') as f:
                        assets[f"assets/{filename}"] = f.read()
                        
        temp_chain = pk.build_chain_from_mjcf(xml_data, assets=assets).to(device=device)
        

        # 确定需要追踪的 29 个关节对应的 Link 名称
        self.target_frame_names = target_frame_names
        
        # 3. 准备常量
        self.default_qpos_joints = self.DEFAULT_QPOS[7:].to(device=device, dtype=dtype)
        self.center_mjcf = torch.tensor([0.0, 0.0, self.ROOT_POS_DEFAULT_Z], device=device, dtype=dtype)
        
        self._compiled_step = None

    def _compute_world_transform(self, rp, height, B):
        """
        计算全局变换矩阵。
        rp: (B, 2) [Roll, Pitch]
        height: (B, 1) 机器人当前的 Pelvis 高度
        """
        zeros = torch.zeros((B, 1), device=self.device, dtype=self.dtype)
        rot_mat = roll_pitch_to_matrix(rp)
        
        # 计算位置平移 P_root
        # 目标是让 MJCF 中的 pelvis 原始位置 (0, 0, 0.793) 变换后位于 (0, 0, height)
        current_pelvis_global = torch.cat([zeros, zeros, height], dim=1) # (B, 3)
        
        # P_root = P_target_global - R_root @ P_mjcf_local
        pos_offset = current_pelvis_global - torch.matmul(rot_mat, self.center_mjcf.unsqueeze(-1)).squeeze(-1)
        
        return rot_mat, pos_offset

    def forward(self, source_qpos, target_qpos, source_rp, target_rp, source_h, target_h, reduction="mean"):
        """
        Args:
            source_qpos, target_qpos: (B, 29) 关节角度偏差
            source_rp, target_rp: (B, 2) [Roll, Pitch]
            source_h, target_h: (B, 1) 骨盆高度 Z
        Returns:
            pos_loss, rot_loss
        """
        B = source_qpos.shape[0]
        
        # 1. FK 计算
        fk_src = self.fk_solver.forward(source_qpos + self.default_qpos_joints)
        fk_tgt = self.fk_solver.forward(target_qpos + self.default_qpos_joints)
        
        # 2. 提取 29 个关节 Link 的变换矩阵 (B, 29, 4, 4)
        mats_src = torch.stack([fk_src[name].get_matrix() for name in self.target_frame_names], dim=1)
        mats_tgt = torch.stack([fk_tgt[name].get_matrix() for name in self.target_frame_names], dim=1)
        
        # 3. 计算全局 Root 变换
        R_s, P_s = self._compute_world_transform(source_rp, source_h, B)
        R_t, P_t = self._compute_world_transform(target_rp, target_h, B)
        
        # 4. 全局位置变换与 Loss
        p_local_s = mats_src[..., :3, 3]
        p_local_t = mats_tgt[..., :3, 3]
        
        p_global_s = torch.matmul(R_s.unsqueeze(1), p_local_s.unsqueeze(-1)).squeeze(-1) + P_s.unsqueeze(1)
        p_global_t = torch.matmul(R_t.unsqueeze(1), p_local_t.unsqueeze(-1)).squeeze(-1) + P_t.unsqueeze(1)
        
        pos_loss = torch.norm(p_global_s - p_global_t, p=2, dim=(1,2))
        # 5. 全局旋转变换与 Loss (Geodesic)
        R_local_s = mats_src[..., :3, :3]
        R_local_t = mats_tgt[..., :3, :3]
        
        R_global_s = torch.matmul(R_s.unsqueeze(1), R_local_s)
        R_global_t = torch.matmul(R_t.unsqueeze(1), R_local_t)
        
        # Geodesic distance: acos((tr(R1 @ R2^T) - 1) / 2)
        R_diff = torch.matmul(R_global_s, R_global_t.transpose(-1, -2))
        trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
        theta = torch.acos(torch.clamp((trace - 1) / 2, -1.0 + 1e-6, 1.0 - 1e-6))
        
        rot_loss = torch.mean(theta**2, dim=1)
        if reduction == "mean":
            pos_loss, rot_loss = pos_loss.mean(), rot_loss.mean()
        elif reduction != "none":
            raise ValueError(f"Unknown reduction: {reduction}")
        
        # self._visualize_batch(p_global_s,p_global_t)
        return pos_loss, rot_loss, p_global_s, p_global_t, R_global_s, R_global_t

    def compile(self):
        if self._compiled_step is not None:
            return self._compiled_step
        print("Compiling Optimized G1 Kinematics with Height Support...")
        # 使用 default 模式以避免 CUDA Graph 导致的卡死问题
        self._compiled_step = torch.compile(self.forward)
        return self._compiled_step
    
    @torch._dynamo.disable
    def _visualize_batch(self, p_source, p_target, sample_idx=10):
        """
        Visualizes the 2D projections (XY, XZ, YZ) of source and target for a single sample.
        
        Args:
            p_source: (B, N_links, 3) Source positions
            p_target: (B, N_links, 3) Target positions
            sample_idx: Which sample in the batch to visualize
        """
        # Move to CPU and select one sample
        p_s = p_source[sample_idx].detach().cpu().numpy()
        p_t = p_target[sample_idx].detach().cpu().numpy()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        views = [
            (0, 1, 'XY Plane (Top View)', 'X', 'Y'),
            (0, 2, 'XZ Plane (Front View)', 'X', 'Z'),
            (1, 2, 'YZ Plane (Side View)', 'Y', 'Z')
        ]
        
        for ax, (dim1, dim2, title, xlabel, ylabel) in zip(axes, views):
            # Plot Source (Red)
            ax.scatter(p_s[:, dim1], p_s[:, dim2], c='r', marker='o', s=30, label='Source', alpha=0.7)
            # Plot Target (Blue)
            ax.scatter(p_t[:, dim1], p_t[:, dim2], c='b', marker='^', s=40, label='Target', alpha=0.7)
            
            # Draw error lines
            for j in range(len(self.target_frame_names)):
                ax.plot([p_s[j, dim1], p_t[j, dim1]], [p_s[j, dim2], p_t[j, dim2]], 'k--', alpha=0.2)
                
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.axis('equal')
            ax.grid(True, alpha=0.3)
            if dim1 == 0 and dim2 == 1: # Only one legend
                ax.legend()
        
        plt.tight_layout()
        plt.savefig('loss_viz_2d.png')
        print("Visualization saved to loss_viz_2d.png")

if __name__ == "__main__":
    # 快速测试
    import time
    device = "cuda"
    g1 = G1Kinematics(device=device)
    compute = g1.compile()
    
    B = 100000
    sq = torch.randn(B, 29, device=device)
    tq = torch.randn(B, 29, device=device)
    srp = torch.randn(B, 2, device=device) * 0.1
    trp = torch.randn(B, 2, device=device) * 0.1
    sh = torch.ones((B, 1), device=device) * 0.75 # 模拟下蹲高度
    th = torch.ones((B, 1), device=device) * 0.80 # 模拟原始高度
    
    torch.cuda.synchronize()
    t0 = time.time()
    p_l, r_l = compute(sq, tq, srp, trp, sh, th)
    torch.cuda.synchronize()
    print(f"Batch {B} (29 links) processed in {(time.time()-t0)*1000:.2f} ms")
    print(f"Pos Loss: {p_l.item():.6f}, Rot Loss: {r_l.item():.6f}")
