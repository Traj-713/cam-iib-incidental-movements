"""
skeleton_trajectory_viewer.py
──────────────────────────────
Side-by-side skeleton trajectory clouds.

Edit the CONFIG section below, then run:
    python skeleton_trajectory_viewer.py
"""

from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection


# ══════════════════════════════════════════════
# CONFIGURE HERE
# ══════════════════════════════════════════════


# 'condition'  → left: baseline,                       right: decoder (all participants pooled)
# 'suspicion'  → left: baseline (all participants),    centre: naive decoder,         right: suspicious decoder
# 'followup'   → left: baseline (orig + followup, two shades), centre: orig decoder,  right: followup decoder
# SPLIT_BY = 'followup'


BASELINE_TRIALS = [1,2,3,4,5,]# 7, 9, 11, 13, 15]
DECODER_TRIALS  = [6, 8, 10, 12, 14]

# SUBSAMPLE = 2  # keep every Nth frame

BASELINE_COLOR     = '#4682B4'   # steel blue
BASELINE_DOM_COLOR = "#162A3B"   # dark (dominant arm, baseline)
DECODER_COLOR      = "#E05D00"   # dark orange
DECODER_DOM_COLOR  = "#672D00"   # dark (dominant arm, decoder)

# suspicion split colours
NAIVE_COLOR     = '#37A624'
NAIVE_DOM_COLOR = "#1A481181"
SUSP_COLOR      = '#BC0DBC'
SUSP_DOM_COLOR  = "#5206527C"

# followup colours
# original session baseline: steel blue (same as BASELINE)
FOLLOWUP_ORIG_BASE_COLOR     = '#4682B4'   # steel blue
FOLLOWUP_ORIG_BASE_DOM_COLOR = '#193145'
# follow-up session baseline: lighter periwinkle blue
FOLLOWUP_SESS_BASE_COLOR     = '#89A8D0'   # light blue
FOLLOWUP_SESS_BASE_DOM_COLOR = '#3A5570'

# decoder clouds
FOLLOWUP_ORIG_DEC_COLOR      = '#CC5500'   # dark orange (original session decoder)
FOLLOWUP_ORIG_DEC_DOM_COLOR  = '#401B00'
FOLLOWUP_SESS_DEC_COLOR      = '#E8955A'   # light orange (follow-up session decoder)
FOLLOWUP_SESS_DEC_DOM_COLOR  = '#7A3D10'

FOLLOWUP_ORIG_DEC_COLOR      = '#CC5500'   # dark orange (original session decoder)
FOLLOWUP_ORIG_DEC_DOM_COLOR  = '#401B00'
FOLLOWUP_SESS_DEC_COLOR      = FOLLOWUP_ORIG_DEC_COLOR   # light orange (follow-up session decoder)
FOLLOWUP_SESS_DEC_DOM_COLOR  = FOLLOWUP_ORIG_DEC_DOM_COLOR

PT_SIZE  = 1.5
PT_ALPHA = 0.15

DOMINANT_ARM_SEGS = {'RShoulder', 'RUArm', 'RFArm', 'RHand'}

EXCLUDE_LEGS = True   # if True, legs shown in grey rather than condition colour
LEG_COLOR    = '#aaaaaa'

# ══════════════════════════════════════════════

BODY_PARTS = [
    'Pelvis','Ab','Chest','Neck','Head',
    'LShoulder','LUArm','LFArm','LHand',
    'RShoulder','RUArm','RFArm','RHand',
    'LThigh','LShin','LFoot',
    'RThigh','RShin','RFoot',
]

LEG_PARTS = [
    'LThigh','LShin','LFoot',
    'RThigh','RShin','RFoot',
]

BONES = [
    ('Pelvis','Ab'),('Ab','Chest'),('Chest','Neck'),('Neck','Head'),
    ('Chest','LShoulder'),('LShoulder','LUArm'),('LUArm','LFArm'),('LFArm','LHand'),
    ('Chest','RShoulder'),('RShoulder','RUArm'),('RUArm','RFArm'),('RFArm','RHand'),
    ('Pelvis','LThigh'),('LThigh','LShin'),('LShin','LFoot'),
    ('Pelvis','RThigh'),('RThigh','RShin'),('RShin','RFoot'),
]

PART_INDEX = {name: i for i, name in enumerate(BODY_PARTS)}
T_PER_PART = 7

# Left/right segment pairs used for label-swapping after mirroring
LR_PAIRS = [(seg, 'R' + seg[1:]) for seg in BODY_PARTS
            if seg.startswith('L') and 'R' + seg[1:] in PART_INDEX]

# ── Coordinate transform ──────────────────────

def quat_inv(q):
    qi = q.copy(); qi[..., :3] *= -1.0; return qi

def quat_to_rotmat(q):
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    xx,yy,zz,xy,xz,yz,wx,wy,wz = x*x,y*y,z*z,x*y,x*z,y*z,w*x,w*y,w*z
    R = np.empty(q.shape[:-1]+(3,3))
    R[...,0,0]=1-2*(yy+zz); R[...,0,1]=2*(xy-wz);   R[...,0,2]=2*(xz+wy)
    R[...,1,0]=2*(xy+wz);   R[...,1,1]=1-2*(xx+zz); R[...,1,2]=2*(yz-wx)
    R[...,2,0]=2*(xz-wy);   R[...,2,1]=2*(yz+wx);   R[...,2,2]=1-2*(xx+yy)
    return R

def quat_mul(q1,q2):
    x1,y1,z1,w1 = q1[...,0],q1[...,1],q1[...,2],q1[...,3]
    x2,y2,z2,w2 = q2[...,0],q2[...,1],q2[...,2],q2[...,3]
    return np.stack([w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2,
                     w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2], axis=-1)

def pelvis_centric(X):
    n_seg = X.shape[1] // T_PER_PART
    pq = X[:,0:4].copy(); pp = X[:,4:7].copy()
    norm = np.linalg.norm(pq, axis=1, keepdims=True)
    pq /= np.where(norm==0, 1, norm)
    pq_inv = quat_inv(pq)
    R_inv  = quat_to_rotmat(pq_inv)
    X_new  = np.zeros_like(X)
    for s in range(n_seg):
        q = X[:,T_PER_PART*s:T_PER_PART*s+4].copy()
        p = X[:,T_PER_PART*s+4:T_PER_PART*s+7].copy()
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q /= np.where(nq==0, 1, nq)
        X_new[:,T_PER_PART*s:T_PER_PART*s+4]   = quat_mul(pq_inv, q)
        X_new[:,T_PER_PART*s+4:T_PER_PART*s+7] = np.einsum('nij,nj->ni', R_inv, p-pp)
    return X_new

def mirror_x(X_pc):
    """
    Flip left-handers to right-handed frame by negating X of all segment positions.
    Keeps Y (up) and Z (forward) intact — only left/right is mirrored.
    Also negates qy and qz of each quaternion to keep rotations consistent.
    """
    X_m = X_pc.copy()
    n_seg = X_pc.shape[1] // T_PER_PART
    for s in range(n_seg):
        base = T_PER_PART * s
        X_m[:, base+4] *= -1
        X_m[:, base+1] *= -1
        X_m[:, base+2] *= -1
    return X_m

def swap_lr_segments(X_pc):
    """
    Swap left and right segment columns in X_pc so that after mirror_x,
    the dominant arm data sits in the R-side segment slots.
    Called immediately after mirror_x for left-handed participants.
    """
    X_new = X_pc.copy()
    for seg_l, seg_r in LR_PAIRS:
        i_l = PART_INDEX[seg_l]
        i_r = PART_INDEX[seg_r]
        sl = slice(T_PER_PART * i_l, T_PER_PART * (i_l + 1))
        sr = slice(T_PER_PART * i_r, T_PER_PART * (i_r + 1))
        X_new[:, sl] = X_pc[:, sr]
        X_new[:, sr] = X_pc[:, sl]
    return X_new

def seg_pos(X_pc, seg):
    col = PART_INDEX[seg]*T_PER_PART+4
    return X_pc[:,col:col+3]

# ── helpers ───────────────────────────────────

def _accumulate_trials(p_dict, trial_ids, buf, mirror=False, subsample=2):
    """Push frames from matching trials into buf (a defaultdict(list)).
    If mirror=True, apply mirror_x to flip left-handers into a right-dominant frame."""
    n_skel = len(BODY_PARTS) * T_PER_PART
    frames = []
    for trial in p_dict.get('trials', []):
        tid  = trial.get('trial_id')
        if tid not in trial_ids:
            continue
        data = trial.get('data')
        if data is None or len(data) == 0:
            continue
        data = np.asarray(data, dtype=float)
        if data.shape[1] < 1 + n_skel:
            continue
        X_pc = pelvis_centric(data[::subsample, 1:1+n_skel])
        if mirror:
            X_pc = mirror_x(X_pc)
            X_pc = swap_lr_segments(X_pc)
        frames.append(X_pc)
        for seg in BODY_PARTS:
            buf[seg].append(seg_pos(X_pc, seg))
    return frames

def _stack(d):
    return {seg: np.concatenate(d[seg], axis=0) if d[seg] else np.empty((0, 3))
            for seg in BODY_PARTS}



def _add_scale_bar(ax, mean_pos, length=0.2):
    """Add a horizontal scale bar of given length (metres) to the bottom of the panel."""
    # Position the scale bar at the front-left corner of the ground plane
    x_start = -0.75
    y_pos   = -0.75
    z_pos   = -1.0

    ax.plot([x_start, x_start + length], [y_pos, y_pos], [z_pos, z_pos],
            color='black', lw=3, zorder=20)
    ax.text(x_start + length / 2, y_pos, z_pos - 0.05,
            f'{int(length * 100)} cm',
            ha='center', va='top', fontsize=14, color='black')


# ── Data loading ──────────────────────────────

def load_clouds(master_obj, split_by='condition', subsample=2):
    """
    Returns clouds depending on SPLIT_BY:

      'condition'  → (baseline_clouds, decoder_clouds, mean_pos)

      'suspicion'  → (baseline_clouds, naive_clouds, suspicious_clouds, mean_pos)

      'followup'   → (orig_baseline_clouds, sess_baseline_clouds,
                      orig_decoder_clouds,  sess_decoder_clouds,  mean_pos)
                     followup_obj must be the dict returned by get_followup_participants().
                     Keys ending in '_2' are follow-up sessions; others are originals.
    """
    baseline_buf = defaultdict(list)
    naive_buf    = defaultdict(list)
    susp_buf     = defaultdict(list)
    all_frames   = []

    # ── condition / suspicion ─────────────────
    if split_by in ('condition', 'suspicion'):
        items = {'single': master_obj} if 'trials' in master_obj else master_obj
        n_loaded = 0
        for pid, p_dict in items.items():
            meta = p_dict.get('metadata', {})
            is_left       = meta.get('handedness') == 'L'
            is_suspicious = meta.get('suspicious', False)

            for trial in p_dict.get('trials', []):
                tid  = trial.get('trial_id')
                data = trial.get('data')
                if data is None or len(data) == 0:
                    continue
                data = np.asarray(data, dtype=float)
                n_skel = len(BODY_PARTS) * T_PER_PART
                if data.shape[1] < 1 + n_skel:
                    continue
                X_pc = pelvis_centric(data[::subsample, 1:1+n_skel])
                if is_left:
                    X_pc = mirror_x(X_pc)
                    X_pc = swap_lr_segments(X_pc)
                all_frames.append(X_pc)

                if split_by == 'condition':
                    if tid in BASELINE_TRIALS:
                        for seg in BODY_PARTS:
                            baseline_buf[seg].append(seg_pos(X_pc, seg))
                    elif tid in DECODER_TRIALS:
                        for seg in BODY_PARTS:
                            naive_buf[seg].append(seg_pos(X_pc, seg))

                elif split_by == 'suspicion':
                    if tid in BASELINE_TRIALS:
                        for seg in BODY_PARTS:
                            baseline_buf[seg].append(seg_pos(X_pc, seg))
                    elif tid in DECODER_TRIALS:
                        target = susp_buf if is_suspicious else naive_buf
                        for seg in BODY_PARTS:
                            target[seg].append(seg_pos(X_pc, seg))

            n_loaded += 1
        print(f'  Loaded {n_loaded} participants.')

    # ── followup ──────────────────────────────
    elif split_by == 'followup':

        orig_base_buf = defaultdict(list)   # original session baseline
        sess_base_buf = defaultdict(list)   # follow-up session baseline
        orig_dec_buf  = defaultdict(list)   # original session decoder
        sess_dec_buf  = defaultdict(list)   # follow-up session decoder

        n_orig = n_sess = 0
        for pid, p_dict in master_obj.items():
            is_left     = p_dict['metadata']['handedness'] == 'L'
            is_followup = pid.endswith('_2')

            base_buf = sess_base_buf if is_followup else orig_base_buf
            dec_buf  = sess_dec_buf  if is_followup else orig_dec_buf

            frames  = _accumulate_trials(p_dict, set(BASELINE_TRIALS), base_buf, mirror=is_left, subsample=subsample)
            frames += _accumulate_trials(p_dict, set(DECODER_TRIALS),  dec_buf,  mirror=is_left, subsample=subsample)
            all_frames.extend(frames)

            if is_followup:
                n_sess += 1
            else:
                n_orig += 1

        print(f'  Loaded {n_orig} original + {n_sess} follow-up sessions.')

    # ── mean_pos from all frames ──────────────
    if all_frames:
        all_X    = np.concatenate(all_frames, axis=0)
        mean_pos = {seg: seg_pos(all_X, seg).mean(axis=0) for seg in BODY_PARTS}
    else:
        mean_pos = {seg: np.zeros(3) for seg in BODY_PARTS}

    if split_by == 'condition':
        return _stack(baseline_buf), _stack(naive_buf), mean_pos
    elif split_by == 'suspicion':
        return _stack(baseline_buf), _stack(naive_buf), _stack(susp_buf), mean_pos
    else:  # followup
        return (_stack(orig_base_buf), _stack(sess_base_buf),
                _stack(orig_dec_buf),  _stack(sess_dec_buf), mean_pos)

# ── Draw one panel ────────────────────────────

def draw_panel(ax, clouds, mean_pos, color, dom_color, title,
               clouds2=None, color2=None, dom_color2=None):
    """
    Draw a single 3-D panel.  If clouds2/color2/dom_color2 are provided a second
    point cloud is overlaid on the same axes (used for the blended baseline panel
    in 'followup' mode).
    """
    ax.set_facecolor('white')
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor('#dddddd')
    ax.tick_params(colors='#aaaaaa', labelsize=0.1)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.label.set_color('#aaaaaa')
    ax.set_xlabel('X', labelpad=1)
    ax.set_ylabel('Y', labelpad=1)
    ax.set_zlabel('Z', labelpad=1)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_zlabel('')
    ax.text2D(0.5, 0.92, title, transform=ax.transAxes,
          fontsize=25, color='k', ha='center', va='top')

    def _scatter_cloud(cloud, col, dom_col):
        for seg in BODY_PARTS:
            pts = cloud.get(seg, np.empty((0, 3)))
            if len(pts) == 0:
                continue
            if seg in LEG_PARTS and EXCLUDE_LEGS:
                c = LEG_COLOR
            elif seg in DOMINANT_ARM_SEGS:
                c = dom_col
            else:
                c = col
            ax.scatter(pts[:,0], pts[:,1], pts[:,2],
                       c=c, s=PT_SIZE, alpha=0.05,
                       depthshade=True, zorder=2)

    _scatter_cloud(clouds, color, dom_color)
    if clouds2 is not None:
        _scatter_cloud(clouds2, color2, dom_color2)

    # skeleton joints
    for seg in BODY_PARTS:
        p = mean_pos[seg]
        ax.scatter(*p, c='black', s=60, depthshade=False, zorder=10)

    # skeleton bones
    bone_segs = [[mean_pos[a], mean_pos[b]] for a, b in BONES]
    ax.add_collection3d(Line3DCollection(bone_segs, colors='black',
                                         linewidths=3.0, alpha=1))

    # ground grid
    lim = 0.8
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-1.1, 0.9)
    g = np.linspace(-lim, lim, 9)
    for v in g:
        ax.plot([v,v], [-lim,lim], [-1.0,-1.0], color='#eeeeee', lw=0.4)
        ax.plot([-lim,lim], [v,v], [-1.0,-1.0], color='#eeeeee', lw=0.4)

    # _add_scale_bar(ax, mean_pos, length=0.2)

    ax.view_init(elev=15, azim=-70)

# ── Main ──────────────────────────────────────

def plot_pointclouds(participants, split_by='condition', subsample=30, savepath=None):


    main_obj   = participants

    print(f'Building clouds (every {subsample}th frame, split_by={split_by}) …')
    clouds = load_clouds(main_obj, subsample=subsample, split_by=split_by)
    print('Done — launching viewer.')

    # ── build figure ──────────────────────────

    if split_by == 'condition':
        baseline_clouds, decoder_clouds, mean_pos = clouds

        fig = plt.figure(figsize=(14, 7), facecolor='white')

        ax_left  = fig.add_subplot(121, projection='3d')
        ax_right = fig.add_subplot(122, projection='3d')

        draw_panel(ax_left,  baseline_clouds, mean_pos, BASELINE_COLOR, BASELINE_DOM_COLOR, 'Baseline')
        draw_panel(ax_right, decoder_clouds,  mean_pos, DECODER_COLOR,  DECODER_DOM_COLOR,  'Decoder')

        fname = 'skeleton_trajectories_condition.png'

    elif split_by == 'suspicion':
        baseline_clouds, naive_clouds, susp_clouds, mean_pos = clouds

        fig = plt.figure(figsize=(20, 7), facecolor='white')

        ax_left   = fig.add_subplot(131, projection='3d')
        ax_centre = fig.add_subplot(132, projection='3d')
        ax_right  = fig.add_subplot(133, projection='3d')

        draw_panel(ax_left,   baseline_clouds, mean_pos, BASELINE_COLOR, BASELINE_DOM_COLOR, 'Baseline (all)')
        draw_panel(ax_centre, naive_clouds,    mean_pos, NAIVE_COLOR,    NAIVE_DOM_COLOR,    'Decoder (naive)')
        draw_panel(ax_right,  susp_clouds,     mean_pos, SUSP_COLOR,     SUSP_DOM_COLOR,     'Decoder (suspicious)')

        fname = 'skeleton_trajectories_suspicion.png'

    elif split_by == 'followup':
        orig_base_clouds, sess_base_clouds, orig_dec_clouds, sess_dec_clouds, mean_pos = clouds

        fig = plt.figure(figsize=(20, 7), facecolor='white')

        ax_left   = fig.add_subplot(131, projection='3d')
        ax_centre = fig.add_subplot(132, projection='3d')
        ax_right  = fig.add_subplot(133, projection='3d')

        draw_panel(ax_left, orig_base_clouds, mean_pos,
                   FOLLOWUP_ORIG_BASE_COLOR, FOLLOWUP_ORIG_BASE_DOM_COLOR,
                   'Baseline (combined)',
                   clouds2=sess_base_clouds,
                   color2=FOLLOWUP_SESS_BASE_COLOR,
                   dom_color2=FOLLOWUP_SESS_BASE_DOM_COLOR)

        draw_panel(ax_centre, orig_dec_clouds, mean_pos,
                   FOLLOWUP_ORIG_DEC_COLOR, FOLLOWUP_ORIG_DEC_DOM_COLOR,
                   'Initial Decoder')

        draw_panel(ax_right, sess_dec_clouds, mean_pos,
                   FOLLOWUP_SESS_DEC_COLOR, FOLLOWUP_SESS_DEC_DOM_COLOR,
                   'Follow-Up Decoder')


    else:
        raise ValueError(f"SPLIT_BY must be 'condition', 'suspicion', or 'followup'; got '{split_by}'")

    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
