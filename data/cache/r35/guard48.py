from pathlib import Path
import os, signal, time, sys
grp=1350107
pid=1350212
scope='run-r93771c8de2c74702b2df29fabead2207.scope'
sensor=Path('/sys/class/hwmon/hwmon6')
assert (sensor/'temp1_label').read_text().strip()=='Tctl' and (sensor/'name').read_text().strip()=='k10temp'
def valid(p,comm,start):
    try:
        d=Path('/proc')/str(p)
        fields=(d/'stat').read_text().split()
        return fields[1]=='('+comm+')' and int(fields[21])==start and int(fields[4])==grp and (d/'cgroup').read_text().strip().endswith('/pesquisa-cpu.slice/'+scope) and fields[2]!='Z'
    except (FileNotFoundError,ProcessLookupError):
        return False
def parent():
    return valid(grp,'time',23182981)
def active():
    return valid(pid,'train',23183348)
def send(sig):
    if parent():
        os.killpg(grp,sig)
    elif active():
        os.kill(pid,sig)
def halt(*a):
    send(signal.SIGSTOP)
    raise SystemExit(143)
for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):
    signal.signal(sig,halt)
assert active() and parent()
assert Path(f'/proc/{pid}/stat').read_text().split()[2]=='T' and Path(f'/proc/{grp}/stat').read_text().split()[2]=='T'
assert os.readlink(f'/proc/{pid}/fd/2').endswith('/RustWeatherML/data/cache/r48/trial.log')
paused=True
t=time.monotonic()
last=t-90
high=0
try:
    while active():
        temp=int((sensor/'temp1_input').read_text())
        assert 0<temp<110000
        high=max(high,temp)
        if temp>=89000 and not paused:
            send(signal.SIGSTOP)
            paused=True
        elif temp<=87750 and paused:
            send(signal.SIGCONT)
            paused=False
        now=time.monotonic()
        if now-last>=60:
            print(time.strftime('%H:%M:%S',time.gmtime()),round(now-t),temp,high,paused,Path(f'/proc/{pid}/stat').read_text().split()[13])
            last=now
        time.sleep(.08)
finally:
    if active():
        send(signal.SIGSTOP)
    elif parent():
        send(signal.SIGCONT)
while parent():time.sleep(.1)
tail=Path('data/cache/r48/trial.log').read_text().splitlines()[-1]
print('completed',round(time.monotonic()-t),tail)
sys.exit(0 if 'Exit status: 0' in tail else 1)
