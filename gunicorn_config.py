import multiprocessing

# Server socket
bind = "0.0.0.0:5000"
backlog = 2048

# Worker processes
workers = multiprocessing.cpu_count() * 2 + 1
worker_class = 'gevent'
worker_connections = 1000
timeout = 30
keepalive = 2

# Logging
accesslog = '/var/log/face-attendance/access.log'
errorlog = '/var/log/face-attendance/error.log'
loglevel = 'warning'

# Process naming
proc_name = 'face_attendance_app'

# Server mechanics
daemon = False
pidfile = '/tmp/face-attendance.pid'
umask = 0
user = None
group = None
tmp_upload_dir = None

# SSL (optional - better to use reverse proxy)
# keyfile = '/path/to/key.pem'
# certfile = '/path/to/cert.pem'