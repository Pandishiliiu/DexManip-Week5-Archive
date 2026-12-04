"""Adapter for the unmerged FR3 desktop runner, without copying its feature branch.

The upstream peg diagnostic provides measured-on-peg filtered normal vectors.
A socket sensor adds five left distal-body filters. Runtime USD bodies and
the upstream URDF must agree; names are never inferred from the robot model.
"""
import json
import xml.etree.ElementTree as ET

import torch

from evaluation.contact_features import FINGERS
from evaluation.contact_pairs import ContactPairBuffer, PairSpec
from evaluation.support_residual.overload import overload_sample


def diagnostic_class(upstream_class):
    class PairDiagnostic(upstream_class):
        inject_faults = False
        def __init__(self, stage, model, output):
            super().__init__(stage, model, output)
            from pxr import UsdPhysics
            from pxr import PhysxSchema
            from isaaclab.sensors import ContactSensor, ContactSensorCfg
            bodies = {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
            urdf = ET.parse(model).getroot()
            links = {l.get("name") for l in urdf.findall("link")
                     if l.find("collision") is not None}
            self.distal = {}
            self.groups = {}
            for side in ("right", "left"):
                selected = []
                for finger in FINGERS:
                    matches = [n for n in links if n.startswith(side+"_")
                               and n == f"{side}_{finger}_DP" and "/World/Robot/"+n in bodies]
                    if len(matches) != 1:
                        raise RuntimeError(f"URDF/USD distal-body mismatch: {side} {finger}: {matches}")
                    selected.append("/World/Robot/"+matches[0])
                self.distal[side] = selected
                self.groups[side] = []
                for distal in selected:
                    descendants = {distal.rsplit("/",1)[-1]}
                    while True:
                        added = {j.find("child").get("link") for j in urdf.findall("joint")
                                 if j.find("parent").get("link") in descendants} - descendants
                        if not added:
                            break
                        descendants |= added
                    self.groups[side].append(sorted("/World/Robot/"+n for n in descendants
                        if n in links and "/World/Robot/"+n in bodies))
            left_filters = [path for group in self.groups["left"] for path in group]
            socket_prim = stage.GetPrimAtPath(self.description["socket_body"])
            PhysxSchema.PhysxContactReportAPI.Apply(socket_prim).CreateThresholdAttr(0.)
            self.left_sensor = ContactSensor(ContactSensorCfg(
                prim_path=self.description["socket_body"],
                filter_prim_paths_expr=left_filters, update_period=0., history_length=0))
            self.right_indices = [[self.links.index(p.rsplit("/",1)[-1]) for p in group]
                                  for group in self.groups["right"]]
            self.left_indices = [[left_filters.index(p) for p in group] for group in self.groups["left"]]
            self.pairs = None
            self.pair_stream = (output/"contact_pairs.jsonl").open("w",encoding="utf8")
            self.phase = "unassigned"
            self.reset_count = -1
            self.description["pair_adapter"] = dict(
                right_hand_peg=dict(measured_body=self.description["peg_body"], filter_groups=self.groups["right"]),
                left_hand_socket=dict(measured_body=self.description["socket_body"],filter_groups=self.groups["left"]),
                peg_socket=dict(measured_body=self.description["peg_body"],filter=self.description["socket_body"]),
                force_scope="world normal vector resultant [N]; not normal+friction wrench",
                stage_source="exact phase from upstream runner; no replacement state machine",
                reward_scope="diagnostic invocation of existing R2 overload function; no FR3 PPO actor",
                control_scope="peg/socket validity also gates upstream previous-substep load transfer")

        def reset(self):
            super().reset()
            self.left_sensor.reset()
            self.reset_count += 1
            if self.pairs is not None:
                self.pairs.reset([0])

        def sample(self, dt, episode, time_s, peg):
            summary = super().sample(dt, episode, time_s, peg)
            self.left_sensor.update(dt, force_recompute=True)
            normal = self.sensor.data.force_matrix_w
            left = self.left_sensor.data.force_matrix_w
            if normal is None:
                raise RuntimeError("Upstream peg contact matrix missing")
            if self.pairs is None:
                self.pairs = ContactPairBuffer(1, [
                    PairSpec("right_hand_peg",self.description["peg_body"],";".join(p for g in self.groups["right"] for p in g),"right"),
                    PairSpec("left_hand_socket",self.description["socket_body"],";".join(p for g in self.groups["left"] for p in g),"left"),
                    PairSpec("peg_socket",self.description["peg_body"],self.description["socket_body"],fingers=1)],
                    device=normal.device,scene_version="upstream-week5-desktop",robot_id="dual-fr3-native-wave",
                    support_mode="recorded separately in effective_config.json")
            forces = {"right_hand_peg":torch.stack([normal[:,:,ids,:].sum(2) for ids in self.right_indices],dim=2),
                      "peg_socket":torch.zeros(1,1,5,3,device=normal.device),
                      "left_hand_socket":torch.zeros(1,1,5,3,device=normal.device) if left is None else
                          torch.stack([left[:,:,ids,:].sum(2) for ids in self.left_indices],dim=2)}
            forces["peg_socket"][:,:,0] = normal[:,:,-1]
            row = dict(episode_id=episode,sim_time=time_s,physics_step=round(time_s/dt),
                control_step=(round(time_s/dt)+1)//2,stage=self.phase,source="REAL_FR3_GPU_PHYSICS",pairs={})
            for pair, raw in forces.items():
                spec = self.pairs.specs[pair]
                original_raw = raw.clone()
                available = torch.ones(1,1,5,dtype=torch.bool,device=normal.device)
                sampled = torch.ones_like(available)
                fault = "none"
                if pair == "left_hand_socket" and left is None:
                    available[:] = False
                if self.inject_faults:
                    if pair == "right_hand_peg" and 2. <= time_s < 2.1:
                        available[0,0,1] = False; fault = "single_channel_missing"
                    if pair == "left_hand_socket" and 3. <= time_s < 3.1:
                        available[:] = False; fault = "pair_missing"
                    if pair == "right_hand_peg" and 4. <= time_s < 4.3:
                        sampled[0,0,0] = False; fault = "stale_injection"
                    if pair == "left_hand_socket" and 5. <= time_s < 5.1:
                        raw = raw.clone(); raw[0,0,0,0] = torch.nan; fault = "nonfinite"
                # Cache clock is globally monotone, although upstream episode time resets.
                now = episode*1000.+time_s
                self.pairs.update(pair,raw,now,present=available,sampled=sampled,
                    measured_body=spec.measured_body,filtered_body=spec.filtered_body)
                sample = self.pairs.consume(pair,now)
                row["pairs"][pair] = {k:json_value(v) for k,v in sample.items()}
                row["pairs"][pair]["raw_sensor_force_w"] = json_value(original_raw)
                row["pairs"][pair]["producer_input_force_w"] = json_value(raw)
                row["pairs"][pair]["fault"] = fault
                row["pairs"][pair]["normalized_value"] = json_value(self.pairs.normalized(pair,now))
            sample = self.pairs.consume("peg_socket",episode*1000.+time_s)
            # Same live socket orientation and insertion axis as upstream task_geometry.
            from isaaclab.utils.math import quat_apply
            # USD transforms may be stale under Fabric; use live PhysX transforms.
            socket_view = self.left_sensor.body_physx_view.get_transforms()
            quat_xyzw = socket_view[:,3:7]
            quat = quat_xyzw[:,[3,0,1,2]]
            axis = quat_apply(quat, normal.new_tensor([[0.,0.,-1.]]))
            direction = torch.isfinite(axis).all(-1) & ((axis.norm(dim=-1)-1).abs()<1e-4)
            stage = torch.full((1,),1 if self.phase in ("insert","insert_hold") else 0,device=normal.device)
            excess, eligible = overload_sample(stage,1,sample["force_w"][:,0,0],axis,direction,
                normal.new_tensor([10.,5.]),force_valid=sample["force_valid"][:,0,0],
                data_fresh=sample["age_s"][:,0,0]<=.1,correct_contact_pair=sample["configured"][:,0,0])
            row.update(overload_eligible=json_value(eligible),overload_excess=json_value(excess),
                overload_reward_diagnostic=json_value(-excess),insertion_axis_w=json_value(axis),
                direction_valid=json_value(direction),fr3_task_reward=None,
                reward_branch="existing_R2_function_diagnostic_only")
            self.pair_stream.write(json.dumps(row,allow_nan=False)+"\n")
            if round(time_s/dt)%120==0:self.pair_stream.flush()
            summary["valid"] = summary["valid"] and bool(sample["force_valid"][0,0,0])
            return summary

        def close(self):
            self.pair_stream.close()
            super().close()
    return PairDiagnostic


def json_value(v):
    from evaluation.episode_reporting import json_values
    return json_values(v.detach().cpu().tolist()) if torch.is_tensor(v) else v
