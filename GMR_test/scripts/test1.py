python3 << 'EOF'
import socket
import struct

# 创建UDP socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

# 绑定到7667端口
sock.bind(('', 7667))

# 加入多播组
group = '239.255.76.67'
mreq = struct.pack('4sL', socket.inet_aton(group), socket.INADDR_ANY)
sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)

print("监听多播 239.255.76.67:7667...")
print("等待10秒...\n")

import time
start = time.time()
count = 0

while time.time() - start < 10:
    try:
        data, addr = sock.recvfrom(1024)
        count += 1
        print(f"✓ 收到数据 from {addr}: {len(data)} bytes")
    except socket.timeout:
        pass

sock.close()

if count > 0:
    print(f"\n✅ 成功! 共{count}条消息")
else:
    print(f"\n❌ 没有收到消息")
EOF