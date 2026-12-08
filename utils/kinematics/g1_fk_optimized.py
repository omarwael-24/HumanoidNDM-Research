import torch
import pytorch_kinematics.transforms as tf
from pytorch_kinematics.transforms.rotation_conversions import axis_and_angle_to_matrix_44

class G1FKFast:
    def __init__(self, device='cpu', dtype=torch.float32):
        self.device = device
        self.dtype = dtype
        self.c_0 = None
        self.c_1 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.7929999828338623], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_2 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.06445199996232986], [0.0, 0.0, 1.0, -0.10270000249147415], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_3 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -0.06445199996232986], [0.0, 0.0, 1.0, -0.10270000249147415], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_4 = None
        self.c_5 = torch.tensor([[1.0, 0.0, 0.0, 0.045249998569488525], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.0833899974822998], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_6 = torch.tensor([[0.9847439527511597, 0.0, -0.17400965094566345, 0.0], [0.0, 1.0, 0.0, 0.052000001072883606], [0.17400965094566345, 0.0, 0.9847439527511597, -0.03046499937772751], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_7 = torch.tensor([[0.9847439527511597, 0.0, -0.17400965094566345, 0.0], [0.0, 1.0, 0.0, -0.052000001072883606], [0.17400965094566345, 0.0, 0.9847439527511597, -0.03046499937772751], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_8 = torch.tensor([[1.0, 0.0, 0.0, -0.003963499795645475], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.04399999976158142], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_9 = torch.tensor([[1.0, 0.0, 0.0, 0.025001000612974167], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.12411999702453613], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_10 = torch.tensor([[1.0, 0.0, 0.0, 0.025001000612974167], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.12411999702453613], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_11 = None
        self.c_12 = torch.tensor([[0.9847439527511597, 0.0, 0.17400965094566345, -0.0782729983329773], [0.0, 1.0, 0.0, 0.0021488999482244253], [-0.17400965094566345, 0.0, 0.9847439527511597, -0.17734000086784363], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_13 = torch.tensor([[0.9847439527511597, 0.0, 0.17400965094566345, -0.0782729983329773], [0.0, 1.0, 0.0, -0.0021488999482244253], [-0.17400965094566345, 0.0, 0.9847439527511597, -0.17734000086784363], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_14 = torch.tensor([[1.0, 0.00019931409042328596, -3.219611521831922e-10, 0.00395630020648241], [-0.00019158999202772975, 0.961246132850647, -0.27569156885147095, 0.10022000223398209], [-5.4948905017226934e-05, 0.27569156885147095, 0.961246132850647, 0.2477799952030182], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_15 = torch.tensor([[1.0, -0.00019931409042328596, -3.219611521831922e-10, 0.00395630020648241], [0.00019158999202772975, 0.961246132850647, 0.27569156885147095, -0.10021000355482101], [-5.4948905017226934e-05, -0.27569156885147095, 0.961246132850647, 0.2477799952030182], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_16 = torch.tensor([[1.0, 0.0, 0.0, -0.03959000110626221], [0.0, 1.0, 0.0, -0.002240000059828162], [0.0, 0.0, 1.0, 0.14791999757289886], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_17 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.2477799952030182], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_18 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -9.444500028621405e-05], [0.0, 0.0, 1.0, -0.30000999569892883], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_19 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 9.444500028621405e-05], [0.0, 0.0, 1.0, -0.30000999569892883], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_20 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.9612622857093811, 0.2756352722644806, 0.03799999877810478], [0.0, -0.2756352722644806, 0.9612622857093811, -0.013830999843776226], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_21 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.9612622857093811, -0.2756352722644806, -0.03799999877810478], [0.0, 0.2756352722644806, 0.9612622857093811, -0.013830999843776226], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_22 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.01755799911916256], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_23 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.01755799911916256], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_24 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.006240000016987324], [0.0, 0.0, 1.0, -0.10320000350475311], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_25 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -0.006240000016987324], [0.0, 0.0, 1.0, -0.10320000350475311], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_26 = torch.tensor([[1.0, 0.0, 0.0, 0.03999999910593033], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.019999999552965164], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_27 = torch.tensor([[1.0, 0.0, 0.0, 0.03999999910593033], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.019999999552965164], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_28 = torch.tensor([[1.0, 0.0, 0.0, 0.015783000737428665], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.08051799982786179], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_29 = torch.tensor([[1.0, 0.0, 0.0, 0.015783000737428665], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.08051799982786179], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_30 = torch.tensor([[1.0, 0.0, 0.0, 0.10000000149011612], [0.0, 1.0, 0.0, 0.001887909951619804], [0.0, 0.0, 1.0, -0.009999999776482582], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_31 = torch.tensor([[1.0, 0.0, 0.0, 0.10000000149011612], [0.0, 1.0, 0.0, -0.001887909951619804], [0.0, 0.0, 1.0, -0.009999999776482582], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_32 = torch.tensor([[1.0, 0.0, 0.0, 0.03799999877810478], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_33 = torch.tensor([[1.0, 0.0, 0.0, 0.03799999877810478], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_34 = torch.tensor([[1.0, 0.0, 0.0, 0.04600000008940697], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_35 = torch.tensor([[1.0, 0.0, 0.0, 0.04600000008940697], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_36 = torch.tensor([[1.0, 0.0, 0.0, 0.07999999821186066], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.c_37 = torch.tensor([[1.0, 0.0, 0.0, 0.07999999821186066], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=dtype, device=device)
        self.axes = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device=device)

    def forward(self, th):
        # th: (Batch, 29)
        b = th.shape[0]
        axes_expanded = self.axes.unsqueeze(0).repeat(b, 1, 1)
        # Compute all joint transforms
        jnt_transforms = axis_and_angle_to_matrix_44(axes_expanded, th)

        # Propagate
        # t_i is the global transform of frame i
        t_0 = torch.eye(4, device=th.device, dtype=th.dtype)
        t_1 = self.c_1
        t_2 = t_1 @ self.c_2 @ jnt_transforms[:, 0]
        t_3 = t_1 @ self.c_3 @ jnt_transforms[:, 6]
        t_4 = t_1 @ jnt_transforms[:, 12]
        t_5 = t_1 @ self.c_5
        t_6 = t_2 @ self.c_6 @ jnt_transforms[:, 1]
        t_7 = t_3 @ self.c_7 @ jnt_transforms[:, 7]
        t_8 = t_4 @ self.c_8 @ jnt_transforms[:, 13]
        t_9 = t_6 @ self.c_9 @ jnt_transforms[:, 2]
        t_10 = t_7 @ self.c_10 @ jnt_transforms[:, 8]
        t_11 = t_8 @ jnt_transforms[:, 14]
        t_12 = t_9 @ self.c_12 @ jnt_transforms[:, 3]
        t_13 = t_10 @ self.c_13 @ jnt_transforms[:, 9]
        t_14 = t_11 @ self.c_14 @ jnt_transforms[:, 15]
        t_15 = t_11 @ self.c_15 @ jnt_transforms[:, 22]
        t_16 = t_11 @ self.c_16
        t_17 = t_11 @ self.c_17
        t_18 = t_12 @ self.c_18 @ jnt_transforms[:, 4]
        t_19 = t_13 @ self.c_19 @ jnt_transforms[:, 10]
        t_20 = t_14 @ self.c_20 @ jnt_transforms[:, 16]
        t_21 = t_15 @ self.c_21 @ jnt_transforms[:, 23]
        t_22 = t_18 @ self.c_22 @ jnt_transforms[:, 5]
        t_23 = t_19 @ self.c_23 @ jnt_transforms[:, 11]
        t_24 = t_20 @ self.c_24 @ jnt_transforms[:, 17]
        t_25 = t_21 @ self.c_25 @ jnt_transforms[:, 24]
        t_26 = t_22 @ self.c_26
        t_27 = t_23 @ self.c_27
        t_28 = t_24 @ self.c_28 @ jnt_transforms[:, 18]
        t_29 = t_25 @ self.c_29 @ jnt_transforms[:, 25]
        t_30 = t_28 @ self.c_30 @ jnt_transforms[:, 19]
        t_31 = t_29 @ self.c_31 @ jnt_transforms[:, 26]
        t_32 = t_30 @ self.c_32 @ jnt_transforms[:, 20]
        t_33 = t_31 @ self.c_33 @ jnt_transforms[:, 27]
        t_34 = t_32 @ self.c_34 @ jnt_transforms[:, 21]
        t_35 = t_33 @ self.c_35 @ jnt_transforms[:, 28]
        t_36 = t_34 @ self.c_36
        t_37 = t_35 @ self.c_37

        return {
            'world': tf.Transform3d(matrix=t_0.unsqueeze(0).expand(b, 4, 4)),
            'pelvis': tf.Transform3d(matrix=t_1.unsqueeze(0).expand(b, 4, 4)),
            'left_hip_pitch_link': tf.Transform3d(matrix=t_2),
            'right_hip_pitch_link': tf.Transform3d(matrix=t_3),
            'waist_yaw_link': tf.Transform3d(matrix=t_4),
            'imu_in_pelvis': tf.Transform3d(matrix=t_5.unsqueeze(0).expand(b, 4, 4)),
            'left_hip_roll_link': tf.Transform3d(matrix=t_6),
            'right_hip_roll_link': tf.Transform3d(matrix=t_7),
            'waist_roll_link': tf.Transform3d(matrix=t_8),
            'left_hip_yaw_link': tf.Transform3d(matrix=t_9),
            'right_hip_yaw_link': tf.Transform3d(matrix=t_10),
            'torso_link': tf.Transform3d(matrix=t_11),
            'left_knee_link': tf.Transform3d(matrix=t_12),
            'right_knee_link': tf.Transform3d(matrix=t_13),
            'left_shoulder_pitch_link': tf.Transform3d(matrix=t_14),
            'right_shoulder_pitch_link': tf.Transform3d(matrix=t_15),
            'imu_in_torso': tf.Transform3d(matrix=t_16),
            'chest': tf.Transform3d(matrix=t_17),
            'left_ankle_pitch_link': tf.Transform3d(matrix=t_18),
            'right_ankle_pitch_link': tf.Transform3d(matrix=t_19),
            'left_shoulder_roll_link': tf.Transform3d(matrix=t_20),
            'right_shoulder_roll_link': tf.Transform3d(matrix=t_21),
            'left_ankle_roll_link': tf.Transform3d(matrix=t_22),
            'right_ankle_roll_link': tf.Transform3d(matrix=t_23),
            'left_shoulder_yaw_link': tf.Transform3d(matrix=t_24),
            'right_shoulder_yaw_link': tf.Transform3d(matrix=t_25),
            'left_foot': tf.Transform3d(matrix=t_26),
            'right_foot': tf.Transform3d(matrix=t_27),
            'left_elbow_link': tf.Transform3d(matrix=t_28),
            'right_elbow_link': tf.Transform3d(matrix=t_29),
            'left_wrist_roll_link': tf.Transform3d(matrix=t_30),
            'right_wrist_roll_link': tf.Transform3d(matrix=t_31),
            'left_wrist_pitch_link': tf.Transform3d(matrix=t_32),
            'right_wrist_pitch_link': tf.Transform3d(matrix=t_33),
            'left_wrist_yaw_link': tf.Transform3d(matrix=t_34),
            'right_wrist_yaw_link': tf.Transform3d(matrix=t_35),
            'left_palm': tf.Transform3d(matrix=t_36),
            'right_palm': tf.Transform3d(matrix=t_37),
        }