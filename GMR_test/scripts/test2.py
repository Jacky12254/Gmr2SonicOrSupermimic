import lcm
import time

# 显式指定多播地址
lc = lcm.LCM('udpm://239.255.76.67:7667?ttl=255')
print("✓ LCM 连接成功")
print("监听多播地址: 239.255.76.67:7667")
print("监听10秒...\n")

received = False
count = 0

def handler(channel, data):
    global received, count
    received = True
    count += 1
    timestamp = time.strftime('%H:%M:%S')
    print(f"[{timestamp}] ✓ {channel:30s} | {len(data):6d} bytes")

lc.subscribe(".*", handler)

for i in range(100):
    lc.handle_timeout(100)
    time.sleep(0.1)

print()
if received:
    print(f"✅ 成功！共收到 {count} 条消息")
else:
    print("❌ 没有收到LCM数据")
    print("\n排查步骤：")
    print("1. 确保 trans 在G1上运行: ssh unitree@192.168.123.164 'ps aux | grep trans'")
    print("2. 确保7667端口在监听: ssh unitree@192.168.123.164 'netstat -tuln | grep 7667'")
    print("3. 试试禁用防火墙: sudo ufw disable")
    print("4. 检查网络: ping 192.168.123.164")
