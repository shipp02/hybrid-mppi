# Host-only observation; sequence gaps invalidate the partial lap.
std_msgs/Header header
string session_id
uint64 course_revision
uint64 sequence
float64 x
float64 y
float64 speed
float64 steering
float64 min_clearance
bool emergency
