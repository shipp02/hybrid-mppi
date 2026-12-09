# Row-major CSV-compatible waypoints: x,y,yaw,v. Header frame is the route frame.
std_msgs/Header header
string session_id
uint64 revision
string update_id
float64[] waypoints
# Original controller route for reset, unchanged across approved updates.
float64[] base_waypoints
# Optional per-waypoint adaptation budget, retained across adapter restarts.
float64[] lateral_accel
# Controller-owned limits, carried with the active course for adapter bootstrap.
float64 min_speed
float64 max_speed
float64 min_accel
float64 max_accel
float64 max_steer
