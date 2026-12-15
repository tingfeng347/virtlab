# Using VirtLab

The installed app starts with a private, editable copy of the desktop pick-and-place project. Choose File → New Project for a fresh Panda bench with no history or example conversations.

## Inspect a failure

1. The tutorial starts in Debug at 4.20 s. Press Space to play or pause. Scrub the lower timeline to inspect contact with the rim of the bin.
2. Open Agent. The tutorial includes an example exchange in each workspace based on local records. Choose New Debug Branch at 3.80 s. Move the placement target by +4 cm along Y and confirm.
3. Close the Agent panel by clicking Agent again. In Experiments, replay the original and the branch in sync. Select a checkpoint to jump back, or export the comparison. Branches preserve the original result and its evaluation rules.

To intervene yourself, choose manual control in the branch dialog. Press Space to continue, then Enter to save the debug branch. Use Teleoperate to collect a new training demonstration.

## Edit the scene

Select an object and drag an axis, or enter numbers in Properties. Positions and lengths use metres, object rotations use degrees and hinge angles use radians. Right-drag to orbit, Shift-drag or middle-drag to pan, scroll to zoom and double-click to focus. Pick two surfaces with the ruler. Hiding an object changes the observer view only.

Select the bin and ask the offline Agent to “Widen the bin by 4 cm without moving it.” Choose Preview Changes to inspect the geometry and values. Confirm to save a revision. Resolve overlaps or conflicts with manual edits first. Restore an earlier scene through Edit → Revision History. Saved runs keep their original versions.

## Robots

Use File → Import Robot. The file menu offers two variants each of Go2 and Panda. Drag to orbit and double-click to reset. Inspect the joint and actuator mapping, then open the check result for details. Unmatched models can still be inspected and posed. Play a verified Go2 to run the stand controller. Select Panda in the Scene assets to return to the tabletop task.

External MJCF and URDF models must use metres and Z-up, with referenced assets in the same folder or its subfolders. For external files, grant the relevant importer access to the selected files under Settings → Plugins. Revoking permission blocks future imports.

In Settings → Simulation, changes to time step, control rate and gravity apply to new Panda pick-and-place runs. Standalone robots such as Go2 use their own model settings. The checkpoint controls apply to new pick-and-place debug runs and demonstrations. Evaluations and standalone robot runs save a checkpoint every second. Branches inherit the original settings.

## Demonstrations and training

- Choose Sim → Teleoperate. Focus the viewport and press Space to start or pause. The period key advances one control step. Use W/S and A/D for horizontal movement, Q to lower, E to lift, C to close and V to open. Alternatively, left-drag to set the horizontal target and scroll while dragging to adjust height. Press Enter to save. A default episode lasts ten seconds. Change the playback speed in the status bar.
- When the gamepad plug-in is enabled, a compatible controller can use the left stick for horizontal motion, the right stick for height and A/B to grip and release. Use the keyboard if a controller is unavailable. All actions stay in simulation.
- Choose Sim → Record Reference Demo for a scripted example. In Datasets, click the outcome or double-click a segment to edit labels, notes and training selection. On EP_006, select Place in the right-hand annotation list to jump to 6.50 s.
- Choose New in Training. BC learns trajectories from selected demonstrations. PPO learns grip and clearance from rewards with a built-in movement prior. A separate worker saves policy, optimiser and random state at completed iterations. Switching projects keeps jobs running. When you quit, the application lists active jobs, including those left running in previous projects. Disable background training in Settings → General to request a pause after the current iteration. Reopen the original project to check progress.
- Training samples in the log describe learning progress. Use Sim → Evaluate to compare the initial policy, selected checkpoint or compatible jobs. Publish Skill saves a version in this project. Run it on a compatible scene from Skill Library. Only approved observations reach policies. Measurements use simulated noisy marker projections. This example tests small placement changes on a tabletop.

## Devices

In Settings → Rendering, hover over the automatic device to inspect the OpenGL driver. For smoother playback on integrated graphics or a software renderer, try 75% resolution and reduce shadows or anti-aliasing. These settings only affect the observer viewport.

CPU is available immediately. If you have not already made a choice, verified NVIDIA CUDA devices take priority in new jobs. PyTorch builds also offer PyTorch CPU. Auto checks CUDA, ROCm, XPU, MPS and Ascend NPU in that order, then falls back to CPU. Only the optimizer runs on the accelerator. Simulation and evaluation stay on CPU. Small training batches may take longer with acceleration. Resuming requires the original backend, device index and runtime versions. Saved policies remain usable for CPU evaluation.

In PyTorch builds, right-click a training checkpoint, choose Export PyTorch weights and save to a new .pt file. Use Sim → Load Policy to debug it. Only load trusted VirtLab weights. Resuming training requires the original checkpoints or a complete experiment bundle.

## Evaluation and comparison

New projects require the robot to lift the block at least 5 cm with both fingers, release it fully inside the bin and settle it on the floor for 0.5 seconds without any rim contact. An early release fails even if the block lands in the bin. A new grasp and lift can correct the mistake before the time limit.

Open Sim → Evaluation Rules to inspect the time limit, stability window and observations shared with the policy. Select a researcher proposal if one is available. Only Confirm new version saves a change. Historical scores and training jobs keep their original rules. The reference, BC and PPO policies require time and both measured targets.

To compare two Go2 variants, import and run each, then select the two recordings in Experiments. Inspect body height and four-foot support in the final half second. Standalone robot records support playback and comparison. Checkpoint branches are available for pick-and-place runs.

## Files, controls and privacy

Each project keeps scene revisions and recordings in project.virtlab. Save Project also stores layout and can make a database backup. Use project bundles for transfers. Lightweight bundles include scene history and skills. A run bundle includes its parent records and available training inputs. A training job bundle includes its demonstrations, available checkpoints and formal evaluations. The import summary identifies jobs that cannot resume. Only include models you may share. To recover missing assets, import the identical source model.

Datasets can export timed actions, labels and sampled RGB, metric depth and object ID/type arrays. Image sampling always includes the final frame. Use each episode’s segmentation_labels to associate geometry IDs with bodies. Viewer shading, accent and display resolution do not affect observations.

F focuses, G moves, R rotates and S scales. During recording S is a movement key. Use ⌘J to toggle Agent, ⌘S to save, ⌘Z to undo and ⌘⇧Z to redo on macOS. Other systems use Ctrl. Shortcuts are configurable. Escape closes a picker before dismissing Settings. Cancel restores the original appearance.

The offline assistant supports a limited set of workspace commands. Leave the service URL empty for offline use. Check the destination, message and listed workspace data before sending to an external service. Attachments are inserted as text. The local project retains drafts and conversations even when layout restoration is disabled. Keep secrets out of messages and labels. The service key stays in memory for this session.

Turning off tool confirmation allows automatic navigation to a timestamp only when the reference still matches, no draft or dialog is open and playback and recording are idle. Edits, new branches, training and external transfers still need a user action.
