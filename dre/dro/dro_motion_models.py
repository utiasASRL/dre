import numpy as np
import torch


class MotionModel:
    def __init__(self, state_size, device='cpu'):
        self.state_size = state_size
        self.device = device
        self.time = None
        self.num_steps = None
        self.t0 = None

    # time: (N,) int64 timestamps (us), t0: int timestamp (us) of the time origin
    def setTime(self, time, t0):
        time = np.asarray(time, dtype=np.int64)
        self.t0 = int(t0)
        self.time_us = time
        self.time = torch.from_numpy((time - self.t0).astype(np.float32) * np.float32(1.0e-6)).to(self.device)
        self.num_steps = len(time)

    def getLocalTime(self, time):
        return np.float32(int(time) - self.t0) * np.float32(1.0e-6)

    def getInitialState(self):
        return torch.zeros(self.state_size, device=self.device)


class ConstVelConstW(MotionModel):
    # With position_scale > 0, the state also has the position (2,) at t0, in units of position_scale (m),
    # between the velocity and the angular velocity (always last)
    def __init__(self, device='cpu', position_scale=0.0):
        super().__init__(5 if position_scale > 0.0 else 3, device)
        self.position_scale = position_scale
        if position_scale > 0.0:
            self.d_offset = torch.cat((torch.zeros((2, 2)), position_scale * torch.eye(2), torch.zeros((2, 1))), dim=1).to(device)

    # Make sure that state and azimuths are torch tensors
    def getVelPosRot(self, state, with_jac = False):
        with torch.no_grad():
            # The state is an array of size 2. Duplicate it for each azimuth
            rot = state[-1]*self.time.unsqueeze(1)
            pos = torch.stack((state[0]*self.time, state[1]*self.time), dim=1).unsqueeze(2)
            if self.position_scale > 0.0:
                pos = pos + (self.d_offset @ state).reshape(1, 2, 1)
            vel = state[:2].unsqueeze(0).unsqueeze(2).clone()

            # Transform the velocities to body centric
            c_rot = torch.cos(rot)
            s_rot = torch.sin(rot)
            vx_c_rot = vel[:, 0]*c_rot
            vy_s_rot = vel[:, 1]*s_rot
            vx_s_rot = vel[:, 0]*s_rot
            vy_c_rot = vel[:, 1]*c_rot
            vel_body = torch.cat((vx_c_rot + vy_s_rot, vy_c_rot - vx_s_rot), dim=1)

            if not with_jac:
                return vel_body, pos, rot

            d_rot_d_state = torch.zeros((self.num_steps, 1, 1), device=self.device)
            d_rot_d_state[:, :, 0] = self.time.unsqueeze(1)

            d_pos_d_state = torch.zeros((self.num_steps, 2, self.state_size), device=self.device)
            d_pos_d_state[:, 0, 0] = self.time
            d_pos_d_state[:, 1, 1] = self.time
            if self.position_scale > 0.0:
                d_pos_d_state = d_pos_d_state + self.d_offset

            d_vel_body_d_state = torch.zeros((self.num_steps, 2, self.state_size), device=self.device)
            d_vel_body_d_state[:, 0, 0] = c_rot.squeeze()
            d_vel_body_d_state[:, 0, 1] = s_rot.squeeze()
            d_vel_body_d_state[:, 1, 0] = -s_rot.squeeze()
            d_vel_body_d_state[:, 1, 1] = c_rot.squeeze()
            d_vel_body_d_state[:, 0, -1] = vy_c_rot.squeeze()*self.time -vx_s_rot.squeeze()*self.time
            d_vel_body_d_state[:, 1, -1] = -vx_c_rot.squeeze()*self.time -vy_s_rot.squeeze()*self.time

            return vel_body, d_vel_body_d_state, pos, d_pos_d_state, rot, d_rot_d_state

    # Position (2,) and rotation at the given time (us) for the state (host arrays)
    def getPosRotSingleHost(self, state, time):
        state = np.asarray(state, dtype=np.float32)
        local_time = self.getLocalTime(time)
        pos = np.array([state[0]*local_time, state[1]*local_time], dtype=np.float32)
        if self.position_scale > 0.0:
            pos = pos + np.float32(self.position_scale) * state[2:4]
        return pos, np.float32(state[-1]*local_time)


class ConstBodyVelGyro(MotionModel):
    # With position_scale > 0, the state also has the position (2,) at t0, in units of position_scale (m)
    def __init__(self, device='cpu', position_scale=0.0):
        super().__init__(4 if position_scale > 0.0 else 2, device)
        self.position_scale = position_scale
        if position_scale > 0.0:
            self.d_offset = torch.cat((torch.zeros((2, 2)), position_scale * torch.eye(2)), dim=1).to(device)

        self.initialised = False

    def setGyroData(self, gyro_time, gyro_yaw):
        gyro_time = np.asarray(gyro_time)
        self.first_gyro_time = gyro_time[0]
        self.gyro_time = (gyro_time - self.first_gyro_time).astype(np.float64) * 1.0e-6
        self.first_gyro_time = self.first_gyro_time * 1.0e-6
        self.gyro_yaw = np.asarray(gyro_yaw, dtype=np.float64)

        self.bin_integral = (self.gyro_yaw[1:] + self.gyro_yaw[:-1])*(self.gyro_time[1:] - self.gyro_time[:-1])/2.0
        self.coeff = (self.gyro_yaw[1:] - self.gyro_yaw[:-1])/(self.gyro_time[1:] - self.gyro_time[:-1])
        self.coeff = np.concatenate((self.coeff, self.coeff[-1:]))
        self.offset = self.gyro_yaw[:-1] - self.coeff[:-1]*self.gyro_time[:-1]
        self.offset = np.concatenate((self.offset, self.offset[-1:]))

        self.initialised = True

    # Rotation (N,) float32 and integral of the rotation matrix (N, 2, 2) float32 at the times
    # (us) since t0 (us), from the integration of the gyro
    def integrate(self, time, t0):
        time_local = time.astype(np.float64)*1e-6 - self.first_gyro_time
        time_start = float(t0)*1e-6 - self.first_gyro_time
        start_idx = int(np.searchsorted(self.gyro_time, time_start))
        end_idx = np.searchsorted(self.gyro_time, time_local)
        if end_idx[-1] == 0:
            raise ValueError("Time is before the first gyro data: Currently not supported")
        c_start = self.coeff[start_idx-1]
        o_start = self.offset[start_idx-1]
        r = np.zeros(len(time), dtype=np.float32)
        mask = start_idx == end_idx
        r[mask] = ((time_local[mask]*c_start + o_start + time_start*c_start + o_start)*0.5*(time_local[mask] - time_start)).astype(np.float32)

        mask_one = start_idx + 1 == end_idx
        mask_rest = start_idx + 1 < end_idx
        if np.any(mask_one | mask_rest):
            first_bucket = (c_start*time_start + o_start + self.gyro_yaw[start_idx])*0.5*(self.gyro_time[start_idx]-time_start)
            last_bucket = (self.coeff[end_idx-1]*time_local + self.offset[end_idx-1] + self.gyro_yaw[end_idx-1])*0.5*(time_local - self.gyro_time[end_idx-1])
            r[mask_one] = (first_bucket + last_bucket[mask_one]).astype(np.float32)
            cumulative_integral = np.cumsum(self.bin_integral[start_idx:np.max(end_idx)])
            r[mask_rest] = (first_bucket + cumulative_integral[end_idx[mask_rest]-2-start_idx] + last_bucket[mask_rest]).astype(np.float32)

        cos_r = np.cos(r)
        sin_r = np.sin(r)
        delta_time = time_local[1:] - time_local[:-1]
        cumulative_cos_r = np.cumsum((cos_r[:-1]+cos_r[1:])*np.float32(0.5)*delta_time)
        cumulative_sin_r = np.cumsum((sin_r[:-1]+sin_r[1:])*np.float32(0.5)*delta_time)

        R_integral = np.zeros((len(time), 2, 2), dtype=np.float32)
        R_integral[1:, 0, 0] = cumulative_cos_r
        R_integral[1:, 0, 1] = -cumulative_sin_r
        R_integral[1:, 1, 0] = cumulative_sin_r
        R_integral[1:, 1, 1] = cumulative_cos_r
        return r, R_integral

    def setTime(self, time, t0):
        if not self.initialised:
            raise ValueError("Gyro data not set")
        super().setTime(time, t0)
        r, R_integral = self.integrate(self.time_us, self.t0)
        self.r_host = r
        self.r = torch.from_numpy(r).to(self.device)
        self.R_integral = torch.from_numpy(R_integral).to(self.device)


    def getVelPosRot(self, state, with_jac = False):
        with torch.no_grad():
            # The state is an array of size 2. Duplicate it for each azimuth
            rot = self.r.unsqueeze(1)
            body_vel = state[:2].unsqueeze(0)
            pos = self.R_integral @ body_vel.unsqueeze(2)
            if self.position_scale > 0.0:
                pos = pos + (self.d_offset @ state).reshape(1, 2, 1)

            if not with_jac:
                return body_vel, pos, rot

            d_rot_d_state = None

            d_vel_body_d_state = torch.zeros((1, 2, self.state_size), device=self.device)
            d_vel_body_d_state[:, 0, 0] = 1.0
            d_vel_body_d_state[:, 1, 1] = 1.0

            d_pos_d_state = self.R_integral
            if self.position_scale > 0.0:
                d_pos_d_state = torch.nn.functional.pad(self.R_integral, (0, 2)) + self.d_offset

            return body_vel, d_vel_body_d_state, pos, d_pos_d_state, rot, d_rot_d_state

    # Position (2,) and rotation at the given time (us) for the state (host arrays): the gyro
    # integrated on a 625 us grid from t0
    def getPosRotSingleHost(self, state, time):
        state = np.asarray(state, dtype=np.float32)
        time = int(time)
        times = np.arange(self.t0, time, 625, dtype=np.int64)
        if len(times) == 0 or times[-1] != time:
            times = np.concatenate((times, [time]))
        r, R_integral = self.integrate(times, self.t0)
        pos = R_integral[-1] @ state[:2]
        if self.position_scale > 0.0:
            pos = pos + np.float32(self.position_scale) * state[2:]
        return pos, r[-1]
