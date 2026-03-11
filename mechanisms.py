import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, CheckButtons, Slider

# -----------------------
# Fixed points
# -----------------------

A = np.array([0.0, 0.0])
B = np.array([4.0, 0.0])

# Initial lengths
L1_init = 1.5
L2_init = 1.5
L3_init = 1.5

THETA1_INIT = 0.5
THETA3_INIT = 0.0

theta_current = THETA1_INIT
theta3_current = THETA3_INIT
middle_bar_broken = False
assist_transitions = True

# path storage
theta1_path = []
theta3_path = []

last_theta1 = None
last_theta3 = None
last_D = None
last_C = None
last_assembly_sign = None

# Torus radii for 3D configuration-space embedding
TORUS_MAJOR_RADIUS = 2.2
TORUS_MINOR_RADIUS = 0.8
ANALYTIC_NUM_SAMPLES = 900
ANGLE_PLOT_MIN = -2.0 * np.pi
ANGLE_PLOT_MAX = 2.0 * np.pi
JOINT_PICK_RADIUS = 0.45
SIGN_EPS = 1e-9
GEOM_TOL = 1e-9
SAMPLE_MERGE_TOL = 1e-10


# -----------------------
# Geometry helpers
# -----------------------


def circle_intersections(c1, r1, c2, r2):
    d = np.linalg.norm(c2 - c1)

    r_sum = r1 + r2
    r_diff = abs(r1 - r2)

    if d > r_sum + GEOM_TOL or d < r_diff - GEOM_TOL or d < GEOM_TOL:
        return []

    a = (r1**2 - r2**2 + d**2) / (2 * d)
    h_sq = r1**2 - a**2
    if h_sq < -GEOM_TOL:
        return []
    h = np.sqrt(max(h_sq, 0.0))

    p = c1 + a * (c2 - c1) / d

    perp = np.array([-(c2 - c1)[1], (c2 - c1)[0]]) / d

    i1 = p + h * perp
    i2 = p - h * perp

    return [i1, i2]


def choose_intersection(points):
    global last_D

    if len(points) == 0:
        return None

    if last_D is None:
        return points[0]

    dists = [np.linalg.norm(p - last_D) for p in points]

    return points[np.argmin(dists)]


def choose_nearest(points, reference):
    if len(points) == 0:
        return None

    if reference is None:
        return points[0]

    dists = [np.linalg.norm(p - reference) for p in points]

    return points[np.argmin(dists)]


def assembly_sign(C, D):
    v_cb = B - C
    v_cd = D - C
    cross_z = v_cb[0] * v_cd[1] - v_cb[1] * v_cd[0]

    if cross_z > SIGN_EPS:
        return 1
    if cross_z < -SIGN_EPS:
        return -1
    return 0


def solve_configuration(theta1, L1, L2, L3):
    C = A + L1 * np.array([np.cos(theta1), np.sin(theta1)])

    inter = circle_intersections(C, L2, B, L3)

    if not inter:
        return None

    D = choose_intersection(inter)

    return C, D


def solve_from_theta3(theta3, L1, L2, L3):
    D = B - L3 * np.array([np.cos(theta3), np.sin(theta3)])

    inter = circle_intersections(A, L1, D, L2)

    if not inter:
        return None

    C = choose_nearest(inter, last_C)

    return C, D


def solve_from_theta1(theta1, L1, L2, L3, allow_branch_switch=True):
    global last_assembly_sign

    C = A + L1 * np.array([np.cos(theta1), np.sin(theta1)])

    inter = circle_intersections(C, L2, B, L3)

    if not inter:
        return None

    candidates = inter
    if not allow_branch_switch and last_assembly_sign is not None:
        locked = [d for d in inter if assembly_sign(C, d) == last_assembly_sign]
        if len(locked) == 0:
            return None
        candidates = locked

    D = choose_nearest(candidates, last_D)

    return C, D


def solve_from_theta3_locked(theta3, L1, L2, L3, allow_branch_switch=True):
    global last_assembly_sign

    D = B - L3 * np.array([np.cos(theta3), np.sin(theta3)])
    inter = circle_intersections(A, L1, D, L2)

    if not inter:
        return None

    candidates = inter
    if not allow_branch_switch and last_assembly_sign is not None:
        locked = [c for c in inter if assembly_sign(c, D) == last_assembly_sign]
        if len(locked) == 0:
            return None
        candidates = locked

    C = choose_nearest(candidates, last_C)

    return C, D


# -----------------------
# Angle handling
# -----------------------


def unwrap_angle(theta, prev):
    if prev is None:
        return theta

    d = np.arctan2(np.sin(theta - prev), np.cos(theta - prev))

    return prev + d


def angles(C, D):
    t1 = np.arctan2(C[1] - A[1], C[0] - A[0])
    t3 = np.arctan2(B[1] - D[1], B[0] - D[0])

    return t1, t3


def angles_to_torus(theta1_values, theta3_values):
    theta1_values = np.asarray(theta1_values)
    theta3_values = np.asarray(theta3_values)

    x = (TORUS_MAJOR_RADIUS + TORUS_MINOR_RADIUS * np.cos(theta3_values)) * np.cos(theta1_values)
    y = (TORUS_MAJOR_RADIUS + TORUS_MINOR_RADIUS * np.cos(theta3_values)) * np.sin(theta1_values)
    z = TORUS_MINOR_RADIUS * np.sin(theta3_values)

    return x, y, z


def _assign_intersections(points, previous_points):
    p0, p1 = points
    prev0, prev1 = previous_points

    if prev0 is None or prev1 is None:
        return [p0, p1]

    keep_cost = np.linalg.norm(p0 - prev0) + np.linalg.norm(p1 - prev1)
    swap_cost = np.linalg.norm(p0 - prev1) + np.linalg.norm(p1 - prev0)

    if swap_cost < keep_cost:
        return [p1, p0]

    return [p0, p1]


def _merge_sorted_samples(values):
    sorted_values = np.sort(np.asarray(values, dtype=float))
    if sorted_values.size == 0:
        return sorted_values

    merged = [sorted_values[0]]
    for val in sorted_values[1:]:
        if abs(val - merged[-1]) > SAMPLE_MERGE_TOL:
            merged.append(val)

    return np.asarray(merged)


def tangent_theta1_samples(L1, L2, L3, theta_min, theta_max):
    ba = B - A
    ba_norm = np.linalg.norm(ba)
    if ba_norm < GEOM_TOL or L1 < GEOM_TOL:
        return np.array([])

    phi = np.arctan2(ba[1], ba[0])
    targets = [L2 + L3, abs(L2 - L3)]
    values = []

    for target in targets:
        k = (ba_norm**2 + L1**2 - target**2) / (2.0 * L1 * ba_norm)
        if k < -1.0 - GEOM_TOL or k > 1.0 + GEOM_TOL:
            continue
        k = float(np.clip(k, -1.0, 1.0))
        alpha = np.arccos(k)

        for base in (phi + alpha, phi - alpha):
            n_min = int(np.floor((theta_min - base) / (2.0 * np.pi)))
            n_max = int(np.ceil((theta_max - base) / (2.0 * np.pi)))
            for n in range(n_min, n_max + 1):
                theta = base + 2.0 * np.pi * n
                if theta_min - GEOM_TOL <= theta <= theta_max + GEOM_TOL:
                    values.append(theta)

    return _merge_sorted_samples(values)


def compute_analytic_trajectories(L1, L2, L3, num_samples=ANALYTIC_NUM_SAMPLES):
    theta1_uniform = np.linspace(ANGLE_PLOT_MIN, ANGLE_PLOT_MAX, num_samples)
    theta1_turning = tangent_theta1_samples(L1, L2, L3, ANGLE_PLOT_MIN, ANGLE_PLOT_MAX)
    theta1_grid = _merge_sorted_samples(np.concatenate([theta1_uniform, theta1_turning]))

    theta1_branches = [[], []]
    theta3_branches = [[], []]

    previous_points = [None, None]
    previous_t3 = [None, None]

    for theta1 in theta1_grid:
        C = A + L1 * np.array([np.cos(theta1), np.sin(theta1)])
        points = circle_intersections(C, L2, B, L3)

        if len(points) == 1:
            points = [points[0], points[0]]

        if len(points) != 2:
            for branch_index in (0, 1):
                theta1_branches[branch_index].append(np.nan)
                theta3_branches[branch_index].append(np.nan)
                previous_points[branch_index] = None
                previous_t3[branch_index] = None
            continue

        assigned_points = _assign_intersections(points, previous_points)

        for branch_index, point in enumerate(assigned_points):
            theta3 = np.arctan2(B[1] - point[1], B[0] - point[0])
            theta3 = unwrap_angle(theta3, previous_t3[branch_index])

            theta1_branches[branch_index].append(theta1)
            theta3_branches[branch_index].append(theta3)

            previous_points[branch_index] = point
            previous_t3[branch_index] = theta3

    return [np.asarray(theta1_branches[0]), np.asarray(theta1_branches[1])], [
        np.asarray(theta3_branches[0]),
        np.asarray(theta3_branches[1]),
    ]


# -----------------------
# Plot setup
# -----------------------

fig = plt.figure(figsize=(15, 5))

ax_mech = fig.add_subplot(131)
ax_conf = fig.add_subplot(132)
ax_torus = fig.add_subplot(133, projection="3d")

plt.subplots_adjust(bottom=0.25)

(line1,) = ax_mech.plot([], [], lw=3)
(line2,) = ax_mech.plot([], [], lw=3)
(line3,) = ax_mech.plot([], [], lw=3)

(joints,) = ax_mech.plot([], [], "ro")

ax_mech.set_aspect("equal")
ax_mech.set_xlim(-3, 6)
ax_mech.set_ylim(-4, 4)
ax_mech.set_title("Mechanism")

(path_plot,) = ax_conf.plot([], [], lw=1)
(point_plot,) = ax_conf.plot([], [], "ro")
(analytic_path_plot_1,) = ax_conf.plot([], [], color="0.45", lw=1, alpha=0.75)
(analytic_path_plot_2,) = ax_conf.plot([], [], color="0.45", lw=1, alpha=0.75)

ax_conf.set_xlabel("θ1")
ax_conf.set_ylabel("θ3")
ax_conf.set_title("Configuration space")
ax_conf.set_xlim(ANGLE_PLOT_MIN, ANGLE_PLOT_MAX)

# torus surface and trajectory
u = np.linspace(0, 2 * np.pi, 50)
v = np.linspace(0, 2 * np.pi, 40)
uu, vv = np.meshgrid(u, v)

torus_x, torus_y, torus_z = angles_to_torus(uu, vv)
ax_torus.plot_surface(
    torus_x,
    torus_y,
    torus_z,
    alpha=0.22,
    linewidth=0,
    color="tab:blue",
    shade=True,
)

(torus_path_plot,) = ax_torus.plot([], [], [], color="tab:red", lw=2)
(torus_point_plot,) = ax_torus.plot([], [], [], "o", color="tab:red")
(analytic_torus_plot_1,) = ax_torus.plot([], [], [], color="0.45", lw=1, alpha=0.7)
(analytic_torus_plot_2,) = ax_torus.plot([], [], [], color="0.45", lw=1, alpha=0.7)

axis_lim = TORUS_MAJOR_RADIUS + TORUS_MINOR_RADIUS + 0.4
ax_torus.set_xlim(-axis_lim, axis_lim)
ax_torus.set_ylim(-axis_lim, axis_lim)
ax_torus.set_zlim(-TORUS_MINOR_RADIUS - 0.4, TORUS_MINOR_RADIUS + 0.4)
ax_torus.set_box_aspect((1, 1, 0.65))
ax_torus.set_xlabel("x")
ax_torus.set_ylabel("y")
ax_torus.set_zlabel("z")
ax_torus.set_title("Configuration torus")


# sliders
ax_l1 = plt.axes([0.15, 0.1, 0.65, 0.03])
ax_l2 = plt.axes([0.15, 0.06, 0.65, 0.03])
ax_l3 = plt.axes([0.15, 0.02, 0.65, 0.03])

slider_L1 = Slider(ax_l1, "L1", 0.5, 3.5, valinit=L1_init)
slider_L2 = Slider(ax_l2, "L2", 0.5, 3.5, valinit=L2_init)
slider_L3 = Slider(ax_l3, "L3", 0.5, 3.5, valinit=L3_init)

ax_break = plt.axes([0.83, 0.02, 0.14, 0.12])
break_checkbox = CheckButtons(
    ax_break,
    ["Break middle bar", "Branch lock"],
    [False, False],
)
ax_break.set_title("Mode", fontsize=9)

ax_reset_path = plt.axes([0.83, 0.16, 0.14, 0.045])
ax_reset_bars = plt.axes([0.83, 0.215, 0.14, 0.045])
reset_path_button = Button(ax_reset_path, "Reset trajectory")
reset_bars_button = Button(ax_reset_bars, "Reset bars")

dragging = False
drag_mode = None


# -----------------------
# Path handling
# -----------------------


def break_path():
    theta1_path.append(np.nan)
    theta3_path.append(np.nan)


def reset_path():
    global theta1_path, theta3_path, last_theta1, last_theta3, last_D, last_C, last_assembly_sign

    theta1_path = []
    theta3_path = []

    last_theta1 = None
    last_theta3 = None
    last_D = None
    last_C = None
    last_assembly_sign = None


def update_analytic_paths():
    if middle_bar_broken:
        analytic_path_plot_1.set_data([], [])
        analytic_path_plot_2.set_data([], [])
        analytic_torus_plot_1.set_data([], [])
        analytic_torus_plot_1.set_3d_properties([])
        analytic_torus_plot_2.set_data([], [])
        analytic_torus_plot_2.set_3d_properties([])
        return

    L1 = slider_L1.val
    L2 = slider_L2.val
    L3 = slider_L3.val

    theta1_branches, theta3_branches = compute_analytic_trajectories(L1, L2, L3)

    analytic_path_plot_1.set_data(theta1_branches[0], theta3_branches[0])
    analytic_path_plot_2.set_data(theta1_branches[1], theta3_branches[1])

    torus_x_1, torus_y_1, torus_z_1 = angles_to_torus(theta1_branches[0], theta3_branches[0])
    torus_x_2, torus_y_2, torus_z_2 = angles_to_torus(theta1_branches[1], theta3_branches[1])

    analytic_torus_plot_1.set_data(torus_x_1, torus_y_1)
    analytic_torus_plot_1.set_3d_properties(torus_z_1)
    analytic_torus_plot_2.set_data(torus_x_2, torus_y_2)
    analytic_torus_plot_2.set_3d_properties(torus_z_2)


# -----------------------
# Update routine
# -----------------------


def update_plot():
    global last_theta1, last_theta3, last_D, last_C, last_assembly_sign, theta3_current

    L1 = slider_L1.val
    L2 = slider_L2.val
    L3 = slider_L3.val

    if middle_bar_broken:
        C = A + L1 * np.array([np.cos(theta_current), np.sin(theta_current)])
        D = B - L3 * np.array([np.cos(theta3_current), np.sin(theta3_current)])
        t1 = theta_current
        t3 = theta3_current
    else:
        result = solve_configuration(theta_current, L1, L2, L3)

        if result is None:
            break_path()
            return

        C, D = result

        t1, t3 = angles(C, D)

        t1 = unwrap_angle(t1, last_theta1)
        t3 = unwrap_angle(t3, last_theta3)

        # detect branch jump
        if last_theta1 is not None:
            if abs(t1 - last_theta1) > 2.0 or abs(t3 - last_theta3) > 2.0:
                break_path()

    # draw mechanism
    line1.set_data([A[0], C[0]], [A[1], C[1]])
    line2.set_data([C[0], D[0]], [C[1], D[1]])
    line3.set_data([D[0], B[0]], [D[1], B[1]])

    if middle_bar_broken:
        line2.set_linestyle("--")
        line2.set_color("0.45")
    else:
        line2.set_linestyle("-")
        line2.set_color("C1")

    joints.set_data([C[0], D[0]], [C[1], D[1]])

    last_theta1 = t1
    last_theta3 = t3
    last_D = D
    last_C = C
    sign = assembly_sign(C, D)
    if sign != 0:
        last_assembly_sign = sign
    theta3_current = t3

    theta1_path.append(t1)
    theta3_path.append(t3)

    path_plot.set_data(theta1_path, theta3_path)
    point_plot.set_data([t1], [t3])

    torus_path_x, torus_path_y, torus_path_z = angles_to_torus(theta1_path, theta3_path)
    torus_point_x, torus_point_y, torus_point_z = angles_to_torus([t1], [t3])

    torus_path_plot.set_data(torus_path_x, torus_path_y)
    torus_path_plot.set_3d_properties(torus_path_z)
    torus_point_plot.set_data(torus_point_x, torus_point_y)
    torus_point_plot.set_3d_properties(torus_point_z)

    ax_conf.relim()
    ax_conf.autoscale_view()
    ax_conf.set_xlim(ANGLE_PLOT_MIN, ANGLE_PLOT_MAX)

    fig.canvas.draw_idle()


# -----------------------
# Mouse interaction
# -----------------------


def on_press(event):
    global dragging, drag_mode
    if event.inaxes == ax_mech:
        if event.xdata is None or event.ydata is None:
            return

        dragging = True
        L1 = slider_L1.val
        L2 = slider_L2.val
        L3 = slider_L3.val
        if middle_bar_broken:
            c_pos = A + L1 * np.array([np.cos(theta_current), np.sin(theta_current)])
            d_pos = B - L3 * np.array([np.cos(theta3_current), np.sin(theta3_current)])
        else:
            result = solve_configuration(theta_current, L1, L2, L3)
            if result is None:
                drag_mode = "mech_theta1"
                return
            c_pos, d_pos = result

        mouse_pos = np.array([event.xdata, event.ydata])

        d_to_c = np.linalg.norm(mouse_pos - c_pos)
        d_to_d = np.linalg.norm(mouse_pos - d_pos)

        if d_to_d <= JOINT_PICK_RADIUS and d_to_d <= d_to_c:
            drag_mode = "mech_theta3"
        else:
            drag_mode = "mech_theta1"
    elif middle_bar_broken and event.inaxes == ax_conf:
        dragging = True
        drag_mode = "conf"


def on_release(event):
    global dragging, drag_mode
    dragging = False
    drag_mode = None


def on_move(event):
    global theta_current, theta3_current, last_C, last_D, last_assembly_sign

    if not dragging:
        return

    if event.xdata is None or event.ydata is None:
        return

    if drag_mode == "mech_theta1" and event.inaxes == ax_mech:
        theta_target = np.arctan2(event.ydata - A[1], event.xdata - A[0])

        if middle_bar_broken:
            theta_current = theta_target
            update_plot()
            return

        L1 = slider_L1.val
        L2 = slider_L2.val
        L3 = slider_L3.val
        result = solve_from_theta1(theta_target, L1, L2, L3, allow_branch_switch=assist_transitions)

        if result is None:
            return

        C, D = result
        t1, t3 = angles(C, D)
        theta_current = unwrap_angle(t1, last_theta1)
        theta3_current = unwrap_angle(t3, last_theta3)
        last_C = C
        last_D = D
        sign = assembly_sign(C, D)
        if sign != 0:
            last_assembly_sign = sign
        update_plot()
        return

    if drag_mode == "mech_theta3" and event.inaxes == ax_mech:
        theta3_target = np.arctan2(B[1] - event.ydata, B[0] - event.xdata)

        if middle_bar_broken:
            theta3_current = theta3_target
            update_plot()
            return

        L1 = slider_L1.val
        L2 = slider_L2.val
        L3 = slider_L3.val
        result = solve_from_theta3_locked(
            theta3_target, L1, L2, L3, allow_branch_switch=assist_transitions
        )

        if result is None:
            return

        C, D = result
        t1, t3 = angles(C, D)
        theta_current = unwrap_angle(t1, last_theta1)
        theta3_current = unwrap_angle(t3, last_theta3)
        last_C = C
        last_D = D
        sign = assembly_sign(C, D)
        if sign != 0:
            last_assembly_sign = sign
        update_plot()
        return

    if drag_mode == "conf" and middle_bar_broken and event.inaxes == ax_conf:
        if event.xdata is None or event.ydata is None:
            return
        theta_current = event.xdata
        theta3_current = event.ydata
        update_plot()


def toggle_middle_bar(_label):
    global middle_bar_broken, assist_transitions, theta3_current

    mode_status = break_checkbox.get_status()
    middle_bar_broken = mode_status[0]
    # Branch lock ON means transitions are disallowed.
    assist_transitions = not mode_status[1]

    if middle_bar_broken:
        L1 = slider_L1.val
        L2 = slider_L2.val
        L3 = slider_L3.val
        result = solve_configuration(theta_current, L1, L2, L3)
        if result is not None:
            C, D = result
            _, theta3_current = angles(C, D)

    reset_path()
    update_analytic_paths()
    update_plot()


def slider_update(val):
    reset_path()
    update_analytic_paths()
    update_plot()


def reset_trajectory_callback(_event):
    reset_path()
    update_plot()


def reset_bars_callback(_event):
    global theta_current, theta3_current

    theta_current = THETA1_INIT
    theta3_current = THETA3_INIT

    if not middle_bar_broken:
        L1 = slider_L1.val
        L2 = slider_L2.val
        L3 = slider_L3.val
        result = solve_configuration(theta_current, L1, L2, L3)
        if result is not None:
            C, D = result
            _, theta3_current = angles(C, D)

    reset_path()
    update_plot()


fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("motion_notify_event", on_move)

slider_L1.on_changed(slider_update)
slider_L2.on_changed(slider_update)
slider_L3.on_changed(slider_update)
break_checkbox.on_clicked(toggle_middle_bar)
reset_path_button.on_clicked(reset_trajectory_callback)
reset_bars_button.on_clicked(reset_bars_callback)

update_analytic_paths()
update_plot()

plt.show()
