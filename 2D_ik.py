import numpy as np 
#starting lengths and angles
lengths = np.array([0.1, 0.2, 0.2])
angles = np.array([0.1, 0.1, 0.1])

#write forward kinematics function first to get current x,y positions of joints
def forward_kinematics(angles, lengths):
    #start from base
    x = [0]
    y = [0]
    #calculate  angle for each joint relative to the previous one)
    joint_rel_angle = 0
    for i in range(len(angles)):
        joint_rel_angle += angles[i] #angle of current is relative to previous so cumulative
        #calculate new x and y positions for each joint = last joint's position + length of current part * cos(x) or sin(y) of relative angle
        new_x = x[-1] + lengths[i] * np.cos(joint_rel_angle)
        new_y = y[-1] + lengths[i] * np.sin(joint_rel_angle)
        x.append(new_x)
        y.append(new_y)
        #all positions are calculated and stored in x,y arrays
    return np.array(x), np.array(y)
def inverse_kinematics_2d(x, y, lengths, angles, iterations):
    #get target position as array and copy angles array
    target = np.array([x,y])
    current_angles = np.copy(angles)
    #loop through iterations and only end if d < .001
    for iteration in range(iterations):
        #loop through joints from end to base, lengths is array so start at end until you reach [0] which is base, step of -1
        for i in range(len(lengths)-1, -1, -1):
            #use fk function get current position of all joints, when iterations go over and over again these positins will continue to update 
            x, y = forward_kinematics(current_angles, lengths)
            #save x,y arrays as a 2d matrix side by side so shows as (x,y) which makes it easy to subtract and get vectors
            joints = np.stack((x,y), axis=1)
            #vector of the joint we are rotating
            current_joint = joints[i]
            #vector of end effector
            end_effector = joints[-1]
            #vector relative to end effector
            vrel_end = end_effector - current_joint
            #vector relative to target
            vrel_target = target - current_joint
            #angle of vectors relative to x-axis, theta = arctan(y/x), array[x,y] so y=[1] x=[0]
            angle_end = np.arctan2(vrel_end[1], vrel_end[0])
            angle_target = np.arctan2(vrel_target[1], vrel_target[0])
            #get delta theta by subtracting them, update current angle by this amount so it is now target angle
            current_angles[i] += (angle_target - angle_end)
            #loop will either end if target reached or go over again now with one joint moved which will change positions of all joints when fk is ran again
            if np.linalg.norm(joints[-1] - target) < 0.001: #runs distance formula by using position of end effector and target as x1y1 x2y2
                return current_angles
    return current_angles

    