import numpy as np 
import matplotlib.pyplot as plt

#starting lengths and angles
lengths = np.array([0.1, 0.2, 0.2])
angles = np.array([0.1, 0.1, 0.1])

#write forward kinematics function first to get current x,y positions of joints
def forward_kinematics(angles, lengths):
    #start from base
    x = [0]
    y = [0]
    z = [0]
    #calculate  angle for each joint relative to the previous one)
    joint_rel_angle = 0
    for i in range(len(angles)):
        joint_rel_angle += angles[i] #angle of current is relative to previous so cumulative
        #calculate new x and y positions for each joint = last joint's position + length of current part * cos(x) or sin(y) or cos(z) of relative angle
        new_x = x[-1] + lengths[i] * np.cos(joint_rel_angle)
        new_y = y[-1] + lengths[i] * np.sin(joint_rel_angle)
        new_z = z[-1] + lengths[i] * np.cos(joint_rel_angle) 
        x.append(new_x)
        y.append(new_y)
        z.append(new_z)
        #all positions are calculated and stored in x,y,z arrays
    return np.array(x), np.array(y), np.array(z)
def inverse_kinematics(x, y, z, lengths, angles, iterations):
    #get target position as array and copy angles array
    target = np.array([x,y,z])
    current_angles = np.copy(angles)
    #loop through iterations and only end if d < .001
    for iteration in range(iterations):
        #loop through joints from end to base, lengths is array so start at end until you reach [0] which is base, step of -1
        for i in range(len(lengths)-1, -1, -1):
            #use fk function get current position of all joints, when iterations go over and over again these positins will continue to update 
            x, y, z = forward_kinematics(current_angles, lengths)
            #save x,y,z arrays as a 3D matrix side by side so shows as (x,y,z) which makes it easy to subtract and get vectors
            joints = np.stack((x,y,z), axis=1)
            #vector of the joint we are rotating
            current_joint = joints[i]
            #vector of end effector
            end_effector = joints[-1]
            #vector relative to end effector
            vrel_end = end_effector - current_joint
            #vector relative to target
            vrel_target = target - current_joint
            #radial distance for each velocity
            r_end = np.linalg.norm(vrel_end)
            r_target = np.linalg.norm(vrel_target)
            #angle of vectors relative to z-axis, theta = arccos(z/r), array[x,y,z] so z=[2]
            if r_end != 0:
                ratio_end = vrel_end[2]/r_end
            else:
                ratio_end = 0
            if r_target != 0:
                ratio_target = vrel_target[2]/r_target
            else:
                ratio_target = 0
            angle_end = np.arccos(ratio_end)
            angle_target = np.arccos(ratio_target)
            #get delta theta by subtracting them, update current angle by this amount so it is now target angle
            current_angles[i] += (angle_target - angle_end)
            #loop will either end if target reached or go over again now with one joint moved which will change positions of all joints when fk is ran again
            if np.linalg.norm(joints[-1] - target) < 0.001: #runs distance formula by using position of end effector and target as x1y1 x2y2
                return current_angles
    return current_angles

#CODE UNDER IS GRAPH TO TEST FUNCTION
# Define a reachable target
target_x, target_y, target_z = (0.2, 0.2, 0.2)

# 1. Run IK to get the required angles
final_angles = inverse_kinematics(target_x, target_y, target_z, lengths, angles, 100)

# 2. Run FK with those new angles to see where the arm actually ended up
x, y, z = forward_kinematics(final_angles, lengths)

# --- Visualization ---
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot the arm links and joints
ax.plot(x, y, z, '-o', color='blue', linewidth=3, markersize=8, label='Robot Arm')

# Plot the target point for reference
ax.scatter(target_x, target_y, target_z, color='red', s=100, label='Target Goal')

# Axis labels and limits
ax.set_title("3D Robot Arm IK Visualization")
ax.set_xlabel("X axis")
ax.set_ylabel("Y axis")
ax.set_zlabel("Z axis")
ax.set_xlim([-0.1, 0.5])
ax.set_ylim([-0.1, 0.5])
ax.set_zlim([-0.1, 0.5])
ax.legend()

plt.show() # Display the final graph