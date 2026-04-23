import socket
import sys
import getopt
import os
import time
PI= 3.14159265359
import math
import time

from commentarysys import director

data_size = 2**17

ophelp=  'Options:\n'
ophelp+= ' --host, -H <host>    TORCS server host. [localhost]\n'
ophelp+= ' --port, -p <port>    TORCS port. [3001]\n'
ophelp+= ' --id, -i <id>        ID for server. [SCR]\n'
ophelp+= ' --steps, -m <#>      Maximum simulation steps. 1 sec ~ 50 steps. [100000]\n'
ophelp+= ' --episodes, -e <#>   Maximum learning episodes. [1]\n'
ophelp+= ' --track, -t <track>  Your name for this track. Used for learning. [unknown]\n'
ophelp+= ' --stage, -s <#>      0=warm up, 1=qualifying, 2=race, 3=unknown. [3]\n'
ophelp+= ' --debug, -d          Output full telemetry.\n'
ophelp+= ' --help, -h           Show this help.\n'
ophelp+= ' --version, -v        Show current version.'
usage= 'Usage: %s [ophelp [optargs]] \n' % sys.argv[0]
usage= usage + ophelp
version= "20130505-2"

def clip(v,lo,hi):
    if v<lo: return lo
    elif v>hi: return hi
    else: return v

def bargraph(x,mn,mx,w,c='X'):
    '''Draws a simple asciiart bar graph. Very handy for
    visualizing what's going on with the data.
    x= Value from sensor, mn= minimum plottable value,
    mx= maximum plottable value, w= width of plot in chars,
    c= the character to plot with.'''
    if not w: return '' # No width!
    if x<mn: x= mn      # Clip to bounds.
    if x>mx: x= mx      # Clip to bounds.
    tx= mx-mn # Total real units possible to show on graph.
    if tx<=0: return 'backwards' # Stupid bounds.
    upw= tx/float(w) # X Units per output char width.
    if upw<=0: return 'what?' # Don't let this happen.
    negpu, pospu, negnonpu, posnonpu= 0,0,0,0
    if mn < 0: # Then there is a negative part to graph.
        if x < 0: # And the plot is on the negative side.
            negpu= -x + min(0,mx)
            negnonpu= -mn + x
        else: # Plot is on pos. Neg side is empty.
            negnonpu= -mn + min(0,mx) # But still show some empty neg.
    if mx > 0: # There is a positive part to the graph
        if x > 0: # And the plot is on the positive side.
            pospu= x - max(0,mn)
            posnonpu= mx - x
        else: # Plot is on neg. Pos side is empty.
            posnonpu= mx - max(0,mn) # But still show some empty pos.
    nnc= int(negnonpu/upw)*'-'
    npc= int(negpu/upw)*c
    ppc= int(pospu/upw)*c
    pnc= int(posnonpu/upw)*'_'
    return '[%s]' % (nnc+npc+ppc+pnc)

class Client():
    def __init__(self,H=None,p=None,i=None,e=None,t=None,s=None,d=None,vision=False):
        self.vision = vision

        self.host= 'localhost'
        self.port= 3001
        self.sid= 'SCR'
        self.maxEpisodes=1 # "Maximum number of learning episodes to perform"
        self.trackname= 'unknown'
        self.stage= 3 # 0=Warm-up, 1=Qualifying 2=Race, 3=unknown <Default=3>
        self.debug= False
        self.maxSteps= 100000  # 50steps/second
        self.parse_the_command_line()
        if H: self.host= H
        if p: self.port= p
        if i: self.sid= i
        if e: self.maxEpisodes= e
        if t: self.trackname= t
        if s: self.stage= s
        if d: self.debug= d
        self.S= ServerState()
        self.R= DriverAction()
        self.setup_connection()
        # Scene policy provider (Granite LLM via Ollama)
        # Set env SCENE_POLICY=0 to disable and free VRAM for commentary LLMs
        if os.environ.get("SCENE_POLICY", "1") == "0":
            print("[ScenePolicy] Disabled via SCENE_POLICY=0")
            self._scene_provider = None
        else:
            try:
                from granite_policy import ScenePolicyProvider
                self._scene_provider = ScenePolicyProvider(shadow=False)
            except Exception as e:
                print(f"[ScenePolicy] Init failed ({e}), running without biases")
                self._scene_provider = None

    def setup_connection(self):
        try:
            self.so= socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except socket.error:
            print('Error: Could not create socket...')
            sys.exit(-1)
        self.so.settimeout(1)

        n_fail = 5
        while True:
            a= "-45 -19 -12 -7 -4 -2.5 -1.7 -1 -.5 0 .5 1 1.7 2.5 4 7 12 19 45"

            initmsg='%s(init %s)' % (self.sid,a)

            try:
                self.so.sendto(initmsg.encode(), (self.host, self.port))
            except socket.error:
                sys.exit(-1)
            sockdata= str()
            try:
                sockdata,addr= self.so.recvfrom(data_size)
                sockdata = sockdata.decode('utf-8')
            except socket.error:
                print("Waiting for server on %d............" % self.port)
                print("Count Down : " + str(n_fail))
                if n_fail < 0:
                    print("relaunch torcs")
                    os.system('pkill torcs')
                    time.sleep(1.0)
                    if self.vision is False:
                        os.system('torcs -nofuel -nodamage -nolaptime &')
                    else:
                        os.system('torcs -nofuel -nodamage -nolaptime -vision &')

                    time.sleep(1.0)
                    os.system('sh autostart.sh')
                    n_fail = 5
                n_fail -= 1

            identify = '***identified***'
            if identify in sockdata:
                print("Client connected on %d.............." % self.port)
                break

    def parse_the_command_line(self):
        try:
            (opts, args) = getopt.getopt(sys.argv[1:], 'H:p:i:m:e:t:s:dhv',
                       ['host=','port=','id=','steps=',
                        'episodes=','track=','stage=',
                        'debug','help','version'])
        except getopt.error as why:
            print('getopt error: %s\n%s' % (why, usage))
            sys.exit(-1)
        try:
            for opt in opts:
                if opt[0] == '-h' or opt[0] == '--help':
                    print(usage)
                    sys.exit(0)
                if opt[0] == '-d' or opt[0] == '--debug':
                    self.debug= True
                if opt[0] == '-H' or opt[0] == '--host':
                    self.host= opt[1]
                if opt[0] == '-i' or opt[0] == '--id':
                    self.sid= opt[1]
                if opt[0] == '-t' or opt[0] == '--track':
                    self.trackname= opt[1]
                if opt[0] == '-s' or opt[0] == '--stage':
                    self.stage= int(opt[1])
                if opt[0] == '-p' or opt[0] == '--port':
                    self.port= int(opt[1])
                if opt[0] == '-e' or opt[0] == '--episodes':
                    self.maxEpisodes= int(opt[1])
                if opt[0] == '-m' or opt[0] == '--steps':
                    self.maxSteps= int(opt[1])
                if opt[0] == '-v' or opt[0] == '--version':
                    print('%s %s' % (sys.argv[0], version))
                    sys.exit(0)
        except ValueError as why:
            print('Bad parameter \'%s\' for option %s: %s\n%s' % (
                                       opt[1], opt[0], why, usage))
            sys.exit(-1)
        if len(args) > 0:
            print('Superflous input? %s\n%s' % (', '.join(args), usage))
            sys.exit(-1)

    def get_servers_input(self):
        '''Server's input is stored in a ServerState object'''
        if not self.so: return
        sockdata= str()

        while True:
            try:
                sockdata,addr= self.so.recvfrom(data_size)
                sockdata = sockdata.decode('utf-8')
            except socket.error:
                print('.', end=' ')
            if '***identified***' in sockdata:
                print("Client connected on %d.............." % self.port)
                continue
            elif '***shutdown***' in sockdata:
                print((("Server has stopped the race on %d. "+
                        "You were in %d place.") %
                        (self.port,self.S.d['racePos'])))
                self.shutdown()
                return
            elif '***restart***' in sockdata:
                print("Server has restarted the race on %d." % self.port)
                self.shutdown()
                return
            elif not sockdata: # Empty?
                continue       # Try again.
            else:
                self.S.parse_server_str(sockdata)
                if self.debug:
                    sys.stderr.write("\x1b[2J\x1b[H") # Clear for steady output.
                    print(self.S)
                break # Can now return from this function.

    def respond_to_server(self):
        if not self.so: return
        try:
            message = repr(self.R)
            self.so.sendto(message.encode(), (self.host, self.port))
        except socket.error as emsg:
            print("Error sending to server: %s Message %s" % (emsg[1],str(emsg[0])))
            sys.exit(-1)
        if self.debug: print(self.R.fancyout())

    def shutdown(self):
        if not self.so: return
        print(("Race terminated or %d steps elapsed. Shutting down %d."
               % (self.maxSteps,self.port)))
        self.so.close()
        self.so = None

class ServerState():
    '''What the server is reporting right now.'''
    def __init__(self):
        self.servstr= str()
        self.d= dict()

    def parse_server_str(self, server_string):
        '''Parse the server string.'''
        self.servstr= server_string.strip()[:-1]
        sslisted= self.servstr.strip().lstrip('(').rstrip(')').split(')(')
        for i in sslisted:
            w= i.split(' ')
            self.d[w[0]]= destringify(w[1:])

    def __repr__(self):
        return self.fancyout()
        out= str()
        for k in sorted(self.d):
            strout= str(self.d[k])
            if type(self.d[k]) is list:
                strlist= [str(i) for i in self.d[k]]
                strout= ', '.join(strlist)
            out+= "%s: %s\n" % (k,strout)
        return out

    def fancyout(self):
        '''Specialty output for useful ServerState monitoring.'''
        out= str()
        sensors= [ # Select the ones you want in the order you want them.
        'stucktimer',
        'fuel',
        'distRaced',
        'distFromStart',
        'opponents',
        'wheelSpinVel',
        'z',
        'speedZ',
        'speedY',
        'speedX',
        'targetSpeed',
        'rpm',
        'skid',
        'slip',
        'track',
        'trackPos',
        'angle',
        ]

        for k in sensors:
            if type(self.d.get(k)) is list: # Handle list type data.
                if k == 'track': # Nice display for track sensors.
                    strout= str()
                    raw_tsens= ['%.1f'%x for x in self.d['track']]
                    strout+= ' '.join(raw_tsens[:9])+'_'+raw_tsens[9]+'_'+' '.join(raw_tsens[10:])
                elif k == 'opponents': # Nice display for opponent sensors.
                    strout= str()
                    for osensor in self.d['opponents']:
                        if   osensor >190: oc= '_'
                        elif osensor > 90: oc= '.'
                        elif osensor > 39: oc= chr(int(osensor/2)+97-19)
                        elif osensor > 13: oc= chr(int(osensor)+65-13)
                        elif osensor >  3: oc= chr(int(osensor)+48-3)
                        else: oc= '?'
                        strout+= oc
                    strout= ' -> '+strout[:18] + ' ' + strout[18:]+' <-'
                else:
                    strlist= [str(i) for i in self.d[k]]
                    strout= ', '.join(strlist)
            else: # Not a list type of value.
                if k == 'gear': # This is redundant now since it's part of RPM.
                    gs= '_._._._._._._._._'
                    p= int(self.d['gear']) * 2 + 2  # Position
                    l= '%d'%self.d['gear'] # Label
                    if l=='-1': l= 'R'
                    if l=='0':  l= 'N'
                    strout= gs[:p]+ '(%s)'%l + gs[p+3:]
                elif k == 'damage':
                    strout= '%6.0f %s' % (self.d[k], bargraph(self.d[k],0,10000,50,'~'))
                elif k == 'fuel':
                    strout= '%6.0f %s' % (self.d[k], bargraph(self.d[k],0,100,50,'f'))
                elif k == 'speedX':
                    cx= 'X'
                    if self.d[k]<0: cx= 'R'
                    strout= '%6.1f %s' % (self.d[k], bargraph(self.d[k],-30,300,50,cx))
                elif k == 'speedY': # This gets reversed for display to make sense.
                    strout= '%6.1f %s' % (self.d[k], bargraph(self.d[k]*-1,-25,25,50,'Y'))
                elif k == 'speedZ':
                    strout= '%6.1f %s' % (self.d[k], bargraph(self.d[k],-13,13,50,'Z'))
                elif k == 'z':
                    strout= '%6.3f %s' % (self.d[k], bargraph(self.d[k],.3,.5,50,'z'))
                elif k == 'trackPos': # This gets reversed for display to make sense.
                    cx='<'
                    if self.d[k]<0: cx= '>'
                    strout= '%6.3f %s' % (self.d[k], bargraph(self.d[k]*-1,-1,1,50,cx))
                elif k == 'stucktimer':
                    if self.d[k]:
                        strout= '%3d %s' % (self.d[k], bargraph(self.d[k],0,300,50,"'"))
                    else: strout= 'Not stuck!'
                elif k == 'rpm':
                    g= self.d['gear']
                    if g < 0:
                        g= 'R'
                    else:
                        g= '%1d'% g
                    strout= bargraph(self.d[k],0,10000,50,g)
                elif k == 'angle':
                    asyms= [
                          "  !  ", ".|'  ", "./'  ", "_.-  ", ".--  ", "..-  ",
                          "---  ", ".__  ", "-._  ", "'-.  ", "'\.  ", "'|.  ",
                          "  |  ", "  .|'", "  ./'", "  .-'", "  _.-", "  __.",
                          "  ---", "  --.", "  -._", "  -..", "  '\.", "  '|."  ]
                    rad= self.d[k]
                    deg= int(rad*180/PI)
                    symno= int(.5+ (rad+PI) / (PI/12) )
                    symno= symno % (len(asyms)-1)
                    strout= '%5.2f %3d (%s)' % (rad,deg,asyms[symno])
                elif k == 'skid': # A sensible interpretation of wheel spin.
                    frontwheelradpersec= self.d['wheelSpinVel'][0]
                    skid= 0
                    if frontwheelradpersec:
                        skid= .5555555555*self.d['speedX']/frontwheelradpersec - .66124
                    strout= bargraph(skid,-.05,.4,50,'*')
                elif k == 'slip': # A sensible interpretation of wheel spin.
                    frontwheelradpersec= self.d['wheelSpinVel'][0]
                    slip= 0
                    if frontwheelradpersec:
                        slip= ((self.d['wheelSpinVel'][2]+self.d['wheelSpinVel'][3]) -
                              (self.d['wheelSpinVel'][0]+self.d['wheelSpinVel'][1]))
                    strout= bargraph(slip,-5,150,50,'@')
                else:
                    strout= str(self.d[k])
            out+= "%s: %s\n" % (k,strout)
        return out

class DriverAction():
    '''What the driver is intending to do (i.e. send to the server).
    Composes something like this for the server:
    (accel 1)(brake 0)(gear 1)(steer 0)(clutch 0)(focus 0)(meta 0) or
    (accel 1)(brake 0)(gear 1)(steer 0)(clutch 0)(focus -90 -45 0 45 90)(meta 0)'''
    def __init__(self):
       self.actionstr= str()
       self.d= { 'accel':0.2,
                   'brake':0,
                  'clutch':0,
                    'gear':1,
                   'steer':0,
                   'focus':[-90,-45,0,45,90],
                    'meta':0
                    }

    def clip_to_limits(self):
        """There pretty much is never a reason to send the server
        something like (steer 9483.323). This comes up all the time
        and it's probably just more sensible to always clip it than to
        worry about when to. The "clip" command is still a snakeoil
        utility function, but it should be used only for non standard
        things or non obvious limits (limit the steering to the left,
        for example). For normal limits, simply don't worry about it."""
        self.d['steer']= clip(self.d['steer'], -1, 1)
        self.d['brake']= clip(self.d['brake'], 0, 1)
        self.d['accel']= clip(self.d['accel'], 0, 1)
        self.d['clutch']= clip(self.d['clutch'], 0, 1)
        if self.d['gear'] not in [-1, 0, 1, 2, 3, 4, 5, 6]:
            self.d['gear']= 0
        if self.d['meta'] not in [0,1]:
            self.d['meta']= 0
        if type(self.d['focus']) is not list or min(self.d['focus'])<-180 or max(self.d['focus'])>180:
            self.d['focus']= 0

    def __repr__(self):
        self.clip_to_limits()
        out= str()
        for k in self.d:
            out+= '('+k+' '
            v= self.d[k]
            if not type(v) is list:
                out+= '%.3f' % v
            else:
                out+= ' '.join([str(x) for x in v])
            out+= ')'
        return out
        return out+'\n'

    def fancyout(self):
        '''Specialty output for useful monitoring of bot's effectors.'''
        out= str()
        od= self.d.copy()
        od.pop('gear','') # Not interesting.
        od.pop('meta','') # Not interesting.
        od.pop('focus','') # Not interesting. Yet.
        for k in sorted(od):
            if k == 'clutch' or k == 'brake' or k == 'accel':
                strout=''
                strout= '%6.3f %s' % (od[k], bargraph(od[k],0,1,50,k[0].upper()))
            elif k == 'steer': # Reverse the graph to make sense.
                strout= '%6.3f %s' % (od[k], bargraph(od[k]*-1,-1,1,50,'S'))
            else:
                strout= str(od[k])
            out+= "%s: %s\n" % (k,strout)
        return out

def destringify(s):
    '''makes a string into a value or a list of strings into a list of
    values (if possible)'''
    if not s: return s
    if type(s) is str:
        try:
            return float(s)
        except ValueError:
            print("Could not find a value in %s" % s)
            return s
    elif type(s) is list:
        if len(s) < 2:
            return destringify(s[0])
        else:
            return [destringify(i) for i in s]

def drive_example(c):
    '''This is only an example. It will get around the track but the
    correct thing to do is write your own `drive()` function.'''
    S,R= c.S.d,c.R.d
    target_speed=160

    R['steer']= S['angle']*25 / PI
    R['steer']-= S['trackPos']*.25

    R['accel'] = max(0.0, min(1.0, R['accel']))
    

    if S['speedX'] < target_speed - (R['steer']*2.5):
        R['accel']+= .4
    else:
        R['accel']-= .2
    if S['speedX']<10:
       R['accel']+= 1/(S['speedX']+.1)

    if ((S['wheelSpinVel'][2]+S['wheelSpinVel'][3]) -
       (S['wheelSpinVel'][0]+S['wheelSpinVel'][1]) > 2):
       R['accel']-= 0.1



    R['gear']=1
    if S['speedX']>60:
        R['gear']=2
    if S['speedX']>100:
        R['gear']=3
    if S['speedX']>140:
        R['gear']=4
    if S['speedX']>190:
        R['gear']=5
    if S['speedX']>220:
        R['gear']=6
    return

"""if __name__ == "__main__":
    C= Client(p=3001)
    for step in range(C.maxSteps,0,-1):
        C.get_servers_input()
        drive_example(C)
        C.respond_to_server()
    C.shutdown()



#############################################
# MODULAR DRIVE LOGIC WITH USER PARAMETERS  #
#############################################

import math

# ================= USER CONFIGURABLE PARAMETERS =================
TARGET_SPEED = 100  # Target speed in km/h. Increasing this makes the car go faster but may reduce stability.
STEER_GAIN = 30     # Steering sensitivity. Higher values make the car turn more aggressively.
CENTERING_GAIN = 0.20  # How strongly the car corrects its position toward the center of the track.
BRAKE_THRESHOLD = 0.9  # Angle threshold for braking. Lower values brake earlier.
GEAR_SPEEDS = [0, 20, 40, 80, 100, 180]  # Speed thresholds for gear shifting.
ENABLE_TRACTION_CONTROL = True  # Toggle traction control system.

# ================= HELPER FUNCTIONS =================
def calculate_steering(S):
    steer = (S['angle'] * STEER_GAIN / math.pi) - (S['trackPos'] * CENTERING_GAIN)
    return max(-1, min(1, steer))

def calculate_throttle(S, R):
    if S['speedX'] < TARGET_SPEED - (R['steer'] * 2.5):
        accel = min(1.0, R['accel'] + 0.4)
    else:
        accel = max(0.0, R['accel'] - 0.2)
    if S['speedX'] < 10:
        accel += 1 / (S['speedX'] + 0.1)
    return max(0.0, min(1.0, accel))

def apply_brakes(S):
    return 0.3 if abs(S['angle']) > BRAKE_THRESHOLD else 0.0

def shift_gears(S):
    gear = 1
    for i, speed in enumerate(GEAR_SPEEDS):
        if S['speedX'] > speed:
            gear = i + 1
    return min(gear, 6)

def traction_control(S, accel):
    if ENABLE_TRACTION_CONTROL:
        if ((S['wheelSpinVel'][2] + S['wheelSpinVel'][3]) - (S['wheelSpinVel'][0] + S['wheelSpinVel'][1])) > 2:
            accel -= 0.1
    return max(0.0, accel)

# ================= MAIN DRIVE FUNCTION =================
def drive_modular(c):
    S, R = c.S.d, c.R.d
    R['steer'] = calculate_steering(S)
    R['accel'] = calculate_throttle(S, R)
    R['brake'] = apply_brakes(S)
    R['accel'] = traction_control(S, R['accel'])
    R['gear'] = shift_gears(S)
    return"""
#############################################
# MODULAR DRIVE LOGIC WITH USER PARAMETERS  #
#############################################


import math
import time

# ================= USER CONFIGURABLE PARAMETERS =================
# --- general ---
TARGET_SPEED_STRAIGHT = 235
TARGET_SPEED_GENTLE  = 200
TARGET_SPEED_SHARP   = 175    # v1 generous ceiling; v2 friction circle does precise control

# --- steering ---
STEER_GAIN = 5.0
CENTERING_GAIN = 0.7
MAX_STEER_RATE = 0.15

# --- braking / lookahead ---
FORWARD_BRAKE_1 = 55
FORWARD_BRAKE_2 = 35
FORWARD_BRAKE_3 = 25

# --- accel control (using acceleration) ---
HIGH_ACCEL_KMHPS = 20.0

# --- RPM / gear ---
UPSHIFT_RPM = 8800
DOWNSHIFT_RPM = 3200
GEAR_SPEEDS_FALLBACK = [0, 65, 115, 165, 210, 255]

# --- traction control ---
ENABLE_TRACTION_CONTROL = False
WHEELSPIN_DIFF_TH = 2.0

# --- slope detection ---
UPHILL_ZV = 0.30
DOWNHILL_ZV = -0.30

TARGET_SPEED_HAIRPIN = 100    # v1 generous ceiling; v2 friction circle does precise control
HAIRPIN_FORWARD_TH = 95
HAIRPIN_CURVE_TH = 0.05


# --- corner speed limit / braking tuning ---
CORNER_VK = 135         # corner speed coefficient: higher = more aggressive (100~140)
CURVE_K0  = 0.03        # below this is essentially a gentle bend
CURVE_K1  = 0.16        # above this is a very tight corner

MAX_FWD_BRAKE = 0.16   # max forward-based brake (keep small to avoid stomping)
FWD_START = 120.0       # forward >= this: forward-braking not applied (90~140)

BRAKE_EXP = 2.2         # forward-brake curve exponent (>2 = "late braking")
OVERSPEED_K = 55.0      # km/h over target to reach "strong brake" (35~55)

TARGET_SPEED_UTURN = 110      # v1 generous ceiling; v2 friction circle does precise control
UTURN_FORWARD_TH = 110
UTURN_CURVE_TH = 0.07


# ================= UTIL =================
def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x



# Module-global, placed above safe_track
_SAFE_TRACK_LAST = [200.0] * 19

def safe_track(S):
    """Ensure track is a list of length 19 with sane distances.
    Key fix: if a sensor returns <=0/NaN/Inf, DO NOT jump to 200 (causes sign flip).
    Instead, reuse last valid value for that sensor index.
    """
    global _SAFE_TRACK_LAST

    t = S.get('track', None)
    if not isinstance(t, list) or len(t) < 19:
        return _SAFE_TRACK_LAST[:]  # reuse the entire previous frame

    out = []
    for i, v in enumerate(t[:19]):
        try:
            fv = float(v)
        except:
            fv = float('nan')

        # Invalid / non-positive: use last frame's value for this index (prevents sudden 200 flip)
        if (not (fv == fv)) or fv <= 0.0 or fv == float('inf') or fv == -float('inf'):
            fv = _SAFE_TRACK_LAST[i]

        # Clamp to sane range, prevent extreme values
        fv = clamp(fv, 0.5, 200.0)

        out.append(fv)
        _SAFE_TRACK_LAST[i] = fv

    return out


# ================= CURVATURE ESTIMATION (v2) =================
# Sensor angles: [-45, -19, -12, -7, -4, -2.5, -1.7, -1, -0.5, 0, 0.5, 1, 1.7, 2.5, 4, 7, 12, 19, 45]
# Only wide-angle pairs (0,18)±45° / (1,17)±19° / (2,16)±12° / (3,15)±7° carry enough signal for curvature

_CURV_PAIRS = [
    (0, 18, 0.20),   # ±45°, widest angle, strongest curvature signal
    (1, 17, 0.30),   # ±19°, good signal with moderate noise (primary)
    (2, 16, 0.30),   # ±12°
    (3, 15, 0.20),   # ±7°
]
TRACKPOS_BIAS_K = 0.35   # trackPos offset compensation coefficient

def estimate_curvature(track, trackPos):
    """Estimate corner curvature from left/right sensor asymmetry.
    Returns (signed_curvature, abs_curvature).
    signed: >0 = left turn (left sensor reads farther), <0 = right turn.
    """
    num, den = 0.0, 0.0
    for Li, Ri, w in _CURV_PAIRS:
        L, R = float(track[Li]), float(track[Ri])
        pair_sum = L + R
        if pair_sum > 2.0:
            num += w * (L - R) / pair_sum   # normalised asymmetry
            den += w
    if den < 0.1:
        return 0.0, 0.0
    raw = num / den
    # Compensate for trackPos offset (car shifted right → left sensor reads farther, not a left turn)
    raw -= TRACKPOS_BIAS_K * trackPos
    return raw, abs(raw)

# --- EMA smoothing ---
ALPHA_FWD      = 0.28    # ~150ms time constant @20Hz
ALPHA_FWD_DROP = 0.55    # fast response when approaching a wall
ALPHA_CURV_RISE = 0.45    # fast response entering a corner
ALPHA_CURV_DROP = 0.40    # fast release exiting a corner (avoid stickiness)

def smoothed_forward(track, c):
    """EMA-smoothed forward distance using min of track[7..11] rather than just track[9]."""
    raw = min(float(track[i]) for i in range(7, 12))
    prev = getattr(c, "_fwd_ema", raw)
    alpha = ALPHA_FWD_DROP if raw < prev else ALPHA_FWD
    s = prev + alpha * (raw - prev)
    c._fwd_ema = s
    return s

def smoothed_curvature(track, trackPos, c):
    """EMA-smoothed curvature estimate (asymmetric alpha: fast in, fast out)."""
    raw_s, raw_a = estimate_curvature(track, trackPos)
    prev = getattr(c, "_curv_ema", raw_s)
    alpha = ALPHA_CURV_RISE if abs(raw_s) >= abs(prev) else ALPHA_CURV_DROP
    s = prev + alpha * (raw_s - prev)
    c._curv_ema = s
    return s, abs(s)

def estimate_lateral_g(S, c):
    """Estimate lateral acceleration from speedY rate of change (cornering load indicator)."""
    vy = float(S.get('speedY', 0.0))
    prev_vy = getattr(c, "_prev_vy", vy)
    c._prev_vy = vy
    dt = 0.05  # 20Hz
    ay = (vy - prev_vy) / dt
    prev_ay = getattr(c, "_ay_ema", 0.0)
    ay_s = prev_ay + 0.35 * (ay - prev_ay)
    c._ay_ema = ay_s
    return ay_s


def weighted_front_sector(track):
    """
    More robust forward visibility: weighted average of sensors 7~11 (higher weight near straight-ahead).
    index: 7,8,9,10,11 correspond to -2,-1,0,+1,+2 degree angles.
    """
    # Weights: centre highest, sides lower
    w = [0.15, 0.25, 0.20, 0.25, 0.15]
    idx = [7, 8, 9, 10, 11]
    s = 0.0
    for wi, ii in zip(w, idx):
        s += wi * float(track[ii])
    return s

def weighted_side_sectors(track):
    """
    More robust left/right sectors: weighted average of (6,7,8) and (10,11,12) respectively.
    """
    # Left: more-forward sensor (8) has higher weight
    wL = [0.25, 0.35, 0.40]; idxL = [6, 7, 8]
    wR = [0.40, 0.35, 0.25]; idxR = [10, 11, 12]
    L = sum(wi * float(track[ii]) for wi, ii in zip(wL, idxL))
    R = sum(wi * float(track[ii]) for wi, ii in zip(wR, idxR))
    return L, R


def get_accel_kmhps(c, S):
    now = time.time()
    v = float(S.get('speedX', 0.0))
    if not hasattr(c, "_prev_t"):
        c._prev_t = now
        c._prev_v = v
        return 0.0
    dt = max(1e-3, now - c._prev_t)
    a = (v - c._prev_v) / dt
    c._prev_t = now
    c._prev_v = v
    return a

MU_CORNER = 1.50          # v1 safety net uses "optimistic" physics; v2 friction circle does precise control
A_BRAKE   = 12.0          # braking deceleration m/s² (increased; original was too conservative)
CURV_TO_R = 16.0          # curvature → radius mapping (v1 generous value; v2 uses friction circle)

def corner_speed_limit(curv_abs, forward, slope):
    """Physics-based speed cap:
    1) Lateral-force limit: v = sqrt(mu*g*R) * 3.6  (curv_abs → radius → limit speed)
    2) Braking-distance limit: v = sqrt(2*a*d) * 3.6  (forward distance → max stoppable speed)
    Returns the minimum of both.
    """
    G = 9.81

    # 1) Curvature → radius → lateral-force limit
    if curv_abs > 0.01:
        R = max(CURV_TO_R / curv_abs, 5.0)
        v_curv = math.sqrt(MU_CORNER * G * R) * 3.6
    else:
        v_curv = 300.0   # essentially straight, no cap

    # 2) Braking-distance limit (v1 safety net: always active at fwd<60; v2 kicks in earlier at fwd<100)
    if forward < 60 or (forward < 100 and curv_abs > 0.14):
        v_dist = math.sqrt(2.0 * A_BRAKE * max(forward, 5.0)) * 3.6
    else:
        v_dist = 300.0

    v = min(v_curv, v_dist)

    if slope == "DOWNHILL":
        v -= 10
    elif slope == "UPHILL":
        v += 5
    elif slope == "ROUGH":
        v -= 15

    return clamp(v, 60, TARGET_SPEED_STRAIGHT)

# ================= CLASSIFICATION HYSTERESIS =================
_SEV = {"STRAIGHT": 0, "GENTLE": 1, "SHARP": 2, "HAIRPIN": 3, "UTURN": 4}
HYSTERESIS_DWELL = 0.50   # fallback ceiling: force downgrade after 0.5s if posture not recovered


def can_exit_turn_state(c, S, prev_turn, forward, curv_abs):
    """Body re-aligned + track position centred + forward opens up → allow downgrade."""
    ang = abs(float(S.get('angle', 0.0)))
    tp  = abs(float(S.get('trackPos', 0.0)))

    if prev_turn == "UTURN":
        stable = (forward > 28 and curv_abs < 0.22 and ang < 0.10 and tp < 0.35)
        need = 4
    elif prev_turn == "HAIRPIN":
        stable = (forward > 40 and curv_abs < 0.16 and ang < 0.09 and tp < 0.30)
        need = 3
    elif prev_turn == "SHARP":
        stable = (forward > 55 and curv_abs < 0.11 and ang < 0.08 and tp < 0.25)
        need = 2
    else:
        return True

    cnt = getattr(c, "_exit_ok_count", 0)
    cnt = cnt + 1 if stable else 0
    c._exit_ok_count = cnt
    return cnt >= need


def apply_hysteresis(c, turn_raw, S=None, forward=0, curv_abs=0):
    """Upgrade immediately; downgrade only when posture recovers (dwell is fallback ceiling)."""
    prev = getattr(c, "_prev_turn", turn_raw)
    prev_rank = _SEV.get(prev, 0)
    new_rank  = _SEV.get(turn_raw, 0)

    if new_rank >= prev_rank:
        # Upgrade → immediate
        c._exit_ok_count = 0
        out = turn_raw
    elif S is not None and can_exit_turn_state(c, S, prev, forward, curv_abs):
        # Downgrade + posture recovered → allow
        out = turn_raw
    elif time.time() - getattr(c, "_turn_t", 0.0) >= HYSTERESIS_DWELL:
        # Downgrade + posture not recovered but timed out → force downgrade (fallback)
        c._exit_ok_count = 0
        out = turn_raw
    else:
        out = prev

    if out != prev:
        c._turn_t = time.time()
    c._prev_turn = out
    return out

# ================= SEGMENT CLASSIFICATION (v2) =================
# Classification thresholds
CURV_STRAIGHT_TH = 0.05    # below this + long forward = STRAIGHT
CURV_GENTLE_TH   = 0.12    # below this = GENTLE
CURV_SHARP_TH    = 0.25    # below this = SHARP, above = UTURN
FWD_WALL_TH      = 30      # very close wall ahead = UTURN
FWD_STRAIGHT_TH  = 140     # very far ahead = STRAIGHT candidate

def classify_segment(S, c=None):
    track = safe_track(S)
    tp = float(S.get('trackPos', 0.0))

    if c is not None:
        # v2: sensor curvature + EMA smoothing, no dependency on speed
        curv_s, curv_a = smoothed_curvature(track, tp, c)
        fwd = smoothed_forward(track, c)
    else:
        # Stateless fallback (used by commentary system etc. without passing c)
        curv_s, curv_a = estimate_curvature(track, tp)
        fwd = min(float(track[i]) for i in range(7, 12))

    # Classification: purely geometry-based, no speed dependency
    if fwd < FWD_WALL_TH:
        turn = "UTURN"
    elif fwd < 50 and curv_a > 0.35:
        turn = "HAIRPIN"
    elif fwd < 70 and curv_a > CURV_SHARP_TH:
        turn = "SHARP"    # UTURN only for truly blind corners where fwd<30
    elif curv_a < CURV_STRAIGHT_TH and fwd > FWD_STRAIGHT_TH:
        turn = "STRAIGHT"
    elif curv_a < CURV_GENTLE_TH and fwd > 55:
        turn = "GENTLE"
    elif curv_a < CURV_SHARP_TH:
        turn = "SHARP"
    else:
        turn = "UTURN"


    if fwd < 40:
        if curv_a > 0.18:
            turn = "UTURN"
        elif curv_a > 0.10:
            turn = "SHARP"

    # --- Multi-sensor dynamic confirmation: prevent gentle bends/straights being misclassified as UTURN ---
    v_x = float(S.get('speedX', 0.0))
    vy = abs(float(S.get('speedY', 0.0)))

    # D1: speedY lateral velocity confirmation — high speed + low lateral shift can't be in a sharp corner
    if turn in ("UTURN", "HAIRPIN") and vy < 3.0 and v_x > 80 and fwd > 50:
        turn = "SHARP" if curv_a > 0.10 else "GENTLE"

    # D2: forward sensor variance — very small variance means symmetric road (straight or wide bend)
    fwd_sensors = [float(track[i]) for i in range(7, 12)]
    fwd_var = max(fwd_sensors) - min(fwd_sensors)
    if turn in ("UTURN", "HAIRPIN") and fwd_var < 5.0 and fwd > 100:
        turn = "GENTLE"

    # D5: track width detection — large sensor sum = wide track, curvature signal unreliable
    track_sum = sum(float(track[i]) for i in range(19))
    if turn in ("UTURN", "HAIRPIN") and track_sum > 800 and fwd > 80:
        turn = "SHARP" if curv_a > 0.15 else "GENTLE"

    # D4: lateral-g confirmation (stateful only)
    if c is not None:
        ay = estimate_lateral_g(S, c)
        # Very low lateral g + classified as sharp corner → downgrade
        if turn in ("UTURN", "HAIRPIN") and abs(ay) < 1.0 and v_x > 80 and fwd > 0:
            turn = "SHARP" if curv_a > 0.10 else "GENTLE"

    # Hysteresis (stateful only)
    if c is not None:
        turn = apply_hysteresis(c, turn, S=S, forward=fwd, curv_abs=curv_a)

    # Direction: use curvature sign (more stable than angle sign)
    direction = "LEFT" if curv_s > 0.03 else ("RIGHT" if curv_s < -0.03 else "NONE")

    # Slope + surface state
    vz = float(S.get('speedZ', 0.0))
    z_val = float(S.get('z', 0.35))
    if z_val < 0.28 or z_val > 0.50:
        slope = "ROUGH"   # abnormal body height (kerb / airborne)
    elif vz > UPHILL_ZV:
        slope = "UPHILL"
    elif vz < DOWNHILL_ZV:
        slope = "DOWNHILL"
    else:
        slope = "FLAT"

    left = float(track[8])
    right = float(track[10])
    return turn, direction, slope, fwd, left, right, curv_a


def compute_corner_bias(S, steer, urgency, forward, exit_fwd_th=75):
    """Attack experience → continuous bias (trail / safety floor / exit window)."""
    v   = float(S.get('speedX', 0.0))
    ang = abs(float(S.get('angle', 0.0)))
    tp  = abs(float(S.get('trackPos', 0.0)))

    # --- Trail braking: large steer → maintain brake; small steer → ease slightly ---
    steer_ratio = clamp(abs(steer) / 0.5, 0.0, 1.0)
    trail = 0.85 + 0.15 * steer_ratio           # 0.85 ~ 1.0
    trail = 1.0 - urgency * (1.0 - trail)        # low urgency → trail ≈ 1.0

    # --- Forward safety floor: very short visibility + high speed → minimum brake ---
    brake_floor = 0.0
    if   forward < 8  and v > 70: brake_floor = 0.55
    elif forward < 12 and v > 75: brake_floor = 0.45
    elif forward < 18 and v > 85: brake_floor = 0.25
    brake_floor *= clamp(urgency / 0.4, 0.0, 1.0)  # no trigger when urgency < 0.4

    # --- Exit window: corner opening + stable body → early throttle + ease steering ---
    exit_accel = 0.0
    steer_ease = 1.0
    if urgency > 0.5 and forward > exit_fwd_th and ang < 0.10 and tp < 0.50:
        openness = clamp((forward - 60) / 40.0, 0.0, 1.0)
        exit_accel = openness * 0.4 * urgency          # max ~0.4
        steer_ease = 1.0 - 0.25 * openness * urgency   # min ~0.75
        # Extra ease when angle still large (prevent over-rotation)
        if ang > 0.06:
            _ang_damp = clamp((ang - 0.06) / 0.14, 0.0, 0.5)
            steer_ease -= 0.10 * _ang_damp              # up to 0.10 extra ease

    return trail, brake_floor, exit_accel, steer_ease


def compute_turn_in_bias(S, c, direction, forward, curve_abs, urgency):
    """Predictive turn-in: apply a light geometric steer bias ahead of PD feedback."""
    if direction == "LEFT":
        d_sign = 1.0
    elif direction == "RIGHT":
        d_sign = -1.0
    else:
        return 0.0

    v   = float(S.get('speedX', 0.0))
    ang = abs(float(S.get('angle', 0.0)))
    tp  = abs(float(S.get('trackPos', 0.0)))

    # Safety gate: stable car + corner ahead + sufficient speed
    if v < 70 or ang > 0.10 or tp > 0.18 or forward > 110:
        return 0.0

    # Three-component weighted blend
    fwd_f  = clamp((110.0 - forward) / 70.0, 0.0, 1.0)    # 110→40: 0→1
    curv_f = clamp((curve_abs - 0.04) / 0.21, 0.0, 1.0)    # 0.04→0.25: 0→1
    urg_f  = clamp(urgency, 0.0, 1.0)

    strength = 0.45 * fwd_f + 0.35 * curv_f + 0.20 * urg_f
    bias = d_sign * strength * 0.12                          # max ±0.12 (gentle nudge)

    # EMA de-bounce (heavier smoothing to prevent jitter before turn-in)
    prev = getattr(c, "_turnin_bias_prev", 0.0)
    bias = 0.25 * bias + 0.75 * prev
    c._turnin_bias_prev = bias
    return bias


_URGENCY_BASE = {"STRAIGHT": 0.0, "GENTLE": 0.25, "SHARP": 0.55,
                 "HAIRPIN": 0.80, "UTURN": 1.0}

def compute_urgency(turn, curv_abs, forward):
    """Continuous urgency 0-1: weighted fusion of discrete turn + real curvature + forward distance; prevents boundary jitter."""
    u_discrete = _URGENCY_BASE.get(turn, 0.5)
    curve_term = clamp((curv_abs - 0.08) / 0.28, 0.0, 1.0)  # 0.08~0.36 → 0~1
    fwd_term   = clamp((100.0 - forward) / 100.0, 0.0, 1.0)  # 100m→0, 0m→1
    return clamp(0.45 * u_discrete + 0.35 * curve_term + 0.20 * fwd_term, 0.0, 1.0)


# --- Scene resolution ---

def resolve_scene(c, S, turn, urgency, forward, recover):
    """
    Collapse scattered scene signals into a single scene label.
    Returns scene name (str) or None (STRAIGHT/GENTLE need no bias).
    Priority: RECOVER > S_BEND > KINK > EXIT_WINDOW > UTURN > HAIRPIN > SHARP
    """
    if recover:
        return None

    now = time.time()
    if getattr(c, "_s_until", 0.0) > now:
        return "S_BEND"
    if getattr(c, "_kink_until", 0.0) > now:
        if turn == "STRAIGHT":
            return "KINK"

    ang = abs(float(S.get('angle', 0.0)))
    tp = abs(float(S.get('trackPos', 0.0)))
    if urgency > 0.5 and forward > 75 and ang < 0.10 and tp < 0.50:
        return "EXIT_WINDOW"

    if turn == "UTURN":
        return "UTURN"
    if turn == "HAIRPIN":
        return "HAIRPIN"
    if turn == "SHARP":
        return "SHARP"

    return None


def detect_recover(c, S, forward):
    """Detect recovery state: off-line and getting worse (dynamic + static + hold debounce + cooldown)."""
    tp  = abs(float(S.get('trackPos', 0.0)))
    ang = abs(float(S.get('angle', 0.0)))
    v   = float(S.get('speedX', 0.0))
    tp_prev = getattr(c, "_tp_prev", tp)
    tp_rate = tp - tp_prev
    c._tp_prev = tp
    if tp < 0.35 and ang < 0.08:
        c._recover_hold = 0
        return False

    recovering = (tp < 0.35 and ang < 0.10 and forward > 22 and tp_rate < 0.02)
    if getattr(c, "_recover_hold", 0) > 0 and recovering:
        c._recover_hold = max(0, getattr(c, "_recover_hold", 0) - 2)
        return c._recover_hold > 0
    # cooldown: brief lockout after exiting RECOVER to prevent immediate re-trigger (extreme conditions can bypass)
    cooldown = getattr(c, "_recover_cooldown", 0)
    if cooldown > 0:
        c._recover_cooldown = cooldown - 1
        if not (tp > 0.55 and ang > 0.10):
            c._recover_hold = max(0, getattr(c, "_recover_hold", 0) - 1)
            return c._recover_hold > 0

    # Static: already off-line
    static  = (tp > 0.55 and ang > 0.12 and v > 20 and tp < 1.05 and forward > 6)
    # Dynamic: getting worse (tp increasing fast + angle + speed)
    dynamic = (tp > 0.30 and tp_rate > 0.06 and ang > 0.06 and v > 50)
    improving = (tp_rate < -0.02 and ang < getattr(c, "_ang_prev", ang) + 0.01)
    c._ang_prev = ang
    triggered = (static or dynamic) and not improving
    prev_hold = getattr(c, "_recover_hold", 0)
    if triggered:
        c._recover_hold = 4        # hold at least 4 frames after trigger
    else:
        c._recover_hold = max(0, prev_hold - 1)
        # hold just expired → start cooldown
        if prev_hold == 1:
            c._recover_cooldown = 6
    return c._recover_hold > 0


def base_target_speed(turn, slope):
    if turn == "STRAIGHT":
        base = TARGET_SPEED_STRAIGHT
    elif turn == "GENTLE":
        base = TARGET_SPEED_GENTLE
    elif turn == "HAIRPIN":
        base = TARGET_SPEED_HAIRPIN
    elif turn == "UTURN":
        base = TARGET_SPEED_UTURN
    else:
        base = TARGET_SPEED_SHARP

    if slope == "DOWNHILL":
        base -= 10
    elif slope == "UPHILL":
        base += 5
    elif slope == "ROUGH":
        base -= 15  # conservative on kerb / airborne
    return base


# ================= CONTROL =================
def calculate_steering(c, S, urgency=0.0, recover=False):
    angle = float(S.get('angle', 0.0))
    track_pos = float(S.get('trackPos', 0.0))
    track = safe_track(S)
    forward = float(track[9])

    # ---------- 0) Start / takeover release: initialise first to avoid a hard steer on frame 1 ----------
    if not hasattr(c, "_steer_inited"):
        c._steer_inited = True
        c._prev_ang = angle
        c._prev_tp = track_pos
        c._prev_steer = 0.0
        c._steer_t0 = time.time()
        return 0.0

    warm = clamp((time.time() - getattr(c, "_steer_t0", time.time())) / 1.0, 0.0, 1.0)  # 0~1, 1s warm-up

    # ---------- 1) deadband: no correction on straights ----------
    # Don't touch the wheel when angle/trackPos are tiny
    if abs(angle) < 0.025:
        angle_eff = 0.0
    else:
        angle_eff = angle

    if abs(track_pos) < 0.040:
        tp_eff = 0.0
    else:
        tp_eff = track_pos

    # --- PINCH / S-bend recover: very short sight + large trackPos -> need faster steering & attack line ---
    v = float(S.get('speedX', 0.0))
    pinch = (forward < 12.0 and abs(track_pos) > 0.55 and abs(angle) < 0.35 and v > 35.0)

    if pinch:
        # Outside line: stop forcing back to centre
        target_pos = clamp(track_pos * 0.55, -0.85, 0.85)  # let target follow current offset a little to avoid over-correction
    else:
        target_pos = 0.0

        # --- S-bend: outside -> inside -> outside (F1 line) ---
        if getattr(c, "_s_until", 0.0) > time.time():
            # phase 0: move to outside line for the first apex
            # phase 1: quickly cut to outside line for the second apex (inverse outside)
            # Advance phase by trackPos crossing zero or angle sign change (lightweight, no complex state machine)
            if not hasattr(c, "_s_t0"):
                c._s_t0 = time.time()

            # Phase advance: by time OR geometry (curvature sign has flipped toward the second apex)
            _phase_time = (time.time() - c._s_t0) > 0.28
            _curv_s, _ = estimate_curvature(track, track_pos)
            _phase_geom = (_curv_s * float(getattr(c, "_s_dir1", 0)) < -0.01)
            if getattr(c, "_s_phase", 0) == 0 and (_phase_time or _phase_geom):
                c._s_phase = 1

            # Outside magnitude: higher speed needs earlier positioning, but keep it small
            mag = clamp(0.18 + 0.0010 * max(0.0, v - 110.0), 0.18, 0.32)
            mag = clamp(mag + getattr(c, "_scene_biases", {}).get("line_aggression", 0.0), 0.10, 0.40)

            # dir=+1 means "first apex goes left" → outside is right → target_pos = +mag (positive trackPos = right)
            if c._s_phase == 0:
                target_pos = -float(getattr(c, "_s_dir1", 0.0)) * mag
            else:
                target_pos = -float(getattr(c, "_s_dir2", 0.0)) * mag

        # KINK: no longer sets target_pos (downgraded to light correction, only micro_lift)

    pos_err = track_pos - target_pos


    # ---------- 2) Straight-line calm mode: larger forward → less correction ----------
    # 40->160 gradually entering straight mode
    straightness = clamp((forward - 40.0) / 120.0, 0.0, 1.0)

    # Centering gain: reduced on straights (avoids hard-right / snaking)
    Kp_tp = 0.70 * (1.0 - 0.70 * straightness)
    # Increase centering gain in recovery (return to line faster, but no hard steering)
    if recover:
        Kp_tp *= 1.35

    # Angle gain: need some alignment on straights too, but not too aggressive
    Kp_ang = 0.95 * (0.65 + 0.35 * (1.0 - straightness))

    # Damping: straights / corner exits need more damping to suppress yaw oscillation
    Kd_tp  = 2.6 + 1.2 * straightness
    Kd_ang = 1.4 + 0.6 * straightness

    # ---------- 3) Derivative damping (pos_err as D term, aligned with target line) ----------
    prev_ang = getattr(c, "_prev_ang", angle_eff)
    ang_rate = (angle_eff - prev_ang) * warm
    c._prev_ang = angle_eff

    prev_pe = getattr(c, "_prev_pe", pos_err)
    pe_rate = (pos_err - prev_pe) * warm
    c._prev_pe = pos_err

    # Proportional term warm-up (smoother start)
    Kp_tp *= (0.25 + 0.75 * warm)
    Kp_ang *= (0.25 + 0.75 * warm)

    steer_raw = (
        + Kp_ang * angle_eff
        - Kp_tp  * pos_err
        - Kd_tp  * pe_rate
        - Kd_ang * ang_rate
    )
    steer_raw = clamp(steer_raw, -1.0, 1.0)

    # ---------- 4) Steer rate limit ----------
    prev = getattr(c, "_prev_steer", 0.0)

    rate = MAX_STEER_RATE
    # KINK: no longer accelerating steer rate (downgraded to light correction)
    if getattr(c, "_s_until", 0.0) > time.time():
        rate = max(rate, MAX_STEER_RATE * 1.35)   # 1.25~1.5
    # Increase steer response when forward is short (tiered, closer = faster)
    if forward < 35:
        rate = max(rate, MAX_STEER_RATE * 1.60)
    elif forward < 55:
        rate = max(rate, MAX_STEER_RATE * 1.35)
    elif forward < 80:
        rate = max(rate, MAX_STEER_RATE * 1.15)
    # Scene: steer rate bias (HAIRPIN/S_BEND/KINK each have their own lever)
    _b = getattr(c, "_scene_biases", {})
    _rs = 1.0 + _b.get("steer_agility", 0.0) + _b.get("steer_smoothing", 0.0) + _b.get("steer_rate_bias", 0.0)
    rate *= clamp(_rs, 0.5, 2.0)

    steer = clamp(steer_raw, prev - rate, prev + rate)
    c._prev_steer = steer
    return steer

def forward_brake_amount(forward, curve_abs, turn, is_kink=False):
    """
    Smaller forward → larger brake, weighted by corner severity:
    - STRAIGHT/GENTLE: mostly inactive (avoids unnecessary braking in gentle bends)
    - SHARP/HAIRPIN: active, with tighter corners weighted more
    - KINK: skips GENTLE/STRAIGHT early return (high-speed micro-deviation needs forward braking)
    """

    # curve_abs is now sensor curvature (0~1.0), no longer |angle| (0~0.3)
    if curve_abs < 0.04:
        return 0.0

    if not is_kink and turn in ("STRAIGHT", "GENTLE") and forward > 50:
        return 0.0

    f = clamp(forward, 0.0, 200.0)
    if f >= FWD_START:
        return 0.0

    # Corner weight k: gentle bend ≈ 0, tight corner ≈ 1 (thresholds matched to sensor curvature scale)
    k = clamp((curve_abs - 0.04) / (0.20 - 0.04), 0.0, 1.0)

    x = (FWD_START - f) / FWD_START   # 0~1
    base = (x ** BRAKE_EXP) * MAX_FWD_BRAKE

    # Almost no braking for gentle bends; amplified for tight corners
    brake = base * (0.10 + 0.90 * k)
    return clamp(brake, 0.0, MAX_FWD_BRAKE)

def overspeed_brake(v, v_limit):
    """
    Professional-driver style: no brake unless over the limit; continuous increase the more over the limit.
    """
    over = v - v_limit
    if over <= 0:
        return 0.0
    # e.g. 45 km/h over → brake ~ 1.0 (then clamped)
    b = over / OVERSPEED_K
    return clamp(b, 0.0, 0.55)


def speed_control(S, steer, v_target, v_limit, a_kmhps, forward, curve_abs, slope, turn):
    v = float(S.get('speedX', 0.0))
    rpm = float(S.get('rpm', 0.0))

    # 1) Main brake from overspeed amount (most like a real driver)
    brake_os = overspeed_brake(v, v_limit)

    # 2) Forward brake as supplement (only in SHARP/HAIRPIN)
    brake_fw = forward_brake_amount(forward, curve_abs, turn)

    brake = max(brake_os, brake_fw)

    # 3) Throttle: give as much as possible when not over the limit; back off near the ceiling
    # v_limit is primary; avoids the "lift at every corner" issue of fixed target_speed
    err = v_target - v

    if brake > 0.35:
        accel = 0.0
    else:
        if err > 10:
            accel = 1.0
        elif err > 2:
            accel = 0.55
        else:
            accel = 0.30

        # Too much acceleration → ease off slightly (prevent wheelspin)
        if a_kmhps > HIGH_ACCEL_KMHPS:
            accel = min(accel, 0.55)

        # Don't pin the throttle when RPM is too high
        if rpm > (UPSHIFT_RPM + 500):
            accel = min(accel, 0.80)

    ang = abs(float(S.get('angle', 0.0)))
    if ang > 0.18:
        accel = min(accel, 0.55)

    return clamp(accel, 0.0, 1.0), clamp(brake, 0.0, 1.0)

def traction_control(S, accel):
    if not ENABLE_TRACTION_CONTROL:
        return accel
    w = S.get('wheelSpinVel', [0, 0, 0, 0])
    if isinstance(w, list) and len(w) >= 4:
        diff = (w[2] + w[3]) - (w[0] + w[1])
        if diff > WHEELSPIN_DIFF_TH:
            accel -= 0.12
    return clamp(accel, 0.0, 1.0)


def apply_grip_budget(c, S, steer_cmd, accel_cmd, brake_cmd):
    """
    Single-pass grip budget limiter:
    - Estimate lateral demand from steer + speed
    - Compute friction-circle budget
    - Scale accel/brake within remaining budget
    - Optional dynamic MU using wheelSpinVel
    - Recovery if angle is totally gone
    Returns: (steer_out, accel_out, brake_out)
    """
    # ---- read once ----
    v_kmh = float(S.get('speedX', 0.0))
    v = max(0.0, v_kmh / 3.6)  # m/s
    angle = float(S.get('angle', 0.0))
    tp = float(S.get('trackPos', 0.0))
    w = S.get('wheelSpinVel', [0, 0, 0, 0])

    # ---- quick recovery: if basically spun, prioritize recovery over budget ----
    if abs(angle) > 1.0:  # ~57 deg
        steer_out = clamp(-0.6 * angle - 0.4 * tp, -1.0, 1.0)
        return steer_out, 0.0, max(brake_cmd, 0.35)

    # ---- parameters (tune) ----
    g = 9.81
    MU_BASE = 1.30          # start conservative; raise when stable
    L = 3.0                 # wheelbase approx
    MAX_STEER_RAD = 0.45    # steer=1 -> ~0.45 rad front wheel angle

    # dynamic mu: rear spin => less grip
    MU = MU_BASE
    if isinstance(w, list) and len(w) >= 4:
        rear = 0.5 * (float(w[2]) + float(w[3]))
        front = 0.5 * (float(w[0]) + float(w[1]))
        if front > 1e-3 and rear > front * 1.12:
            MU *= 0.85  # reduce grip when rear spins

    a_max = MU * g

    # ---- lateral demand (from steer) ----
    steer_in = clamp(steer_cmd, -1.0, 1.0)
    delta = steer_in * MAX_STEER_RAD
    # a_lat ~ v^2/L * tan(delta)
    a_lat = (v * v / max(1e-3, L)) * abs(math.tan(delta))
    lat_ratio = clamp(a_lat / max(1e-6, a_max), 0.0, 1.5)

    # ---- remaining longitudinal budget from friction circle ----
    # lon_ratio_max = sqrt(1 - lat_ratio^2)
    budget = 1.0 - lat_ratio * lat_ratio
    lon_allow = math.sqrt(budget) if budget > 0.0 else 0.0

    # ---- estimate current longitudinal accel (optional shaping) ----
    a_lon = get_accel_kmhps(c, S) / 3.6  # m/s^2
    lon_ratio = min(1.5, abs(a_lon) / max(1e-6, a_max))

    # ---- clamp accel/brake using lon_allow ----
    # interpret accel_cmd/brake_cmd as "desired" [0..1] effort
    accel_out = clamp(accel_cmd, 0.0, 1.0)
    brake_out = clamp(brake_cmd, 0.0, 1.0)

    # 1) if turning hard, cap throttle aggressively (prevents spin)
    if lat_ratio > 0.85:
        accel_out = min(accel_out, 0.30)
    if lat_ratio > 0.95:
        accel_out = min(accel_out, 0.10)

    # 2) friction-circle coupling: cap both using lon_allow
    # allow full long only when lon_allow close to 1
    # maps lon_allow [0..1] -> cap [0.05..1.0]
    cap = 0.05 + 0.95 * lon_allow
    accel_out = min(accel_out, cap)
    brake_out = min(brake_out, cap)

    # 3) if already accelerating too much for budget, cut throttle further
    if a_lon > 0 and lon_ratio > lon_allow + 0.10:
        accel_out = min(accel_out, 0.25)

    # 4) if angle is moderate but still large, additional throttle safety
    if abs(angle) > 0.25:
        accel_out = min(accel_out, 0.25)
    if abs(angle) > 0.35:
        accel_out = 0.0

    return steer_in, accel_out, brake_out

def shift_gears(S):
    """Motorsport-style gear shifting: skip-downshift, delayed upshift, pre-corner active downshift."""
    current_gear = int(S.get('gear', 1))
    rpm = float(S.get('rpm', 0.0))
    v = float(S.get('speedX', 0.0))
    w = S.get('wheelSpinVel', [0, 0, 0, 0])

    # Approximate top speed per gear (km/h) for skip-downshift calculation
    # GEAR_SPEEDS_FALLBACK = [0, 65, 115, 165, 210, 255]
    gear_v_max = GEAR_SPEEDS_FALLBACK

    # 1. Reverse and standstill
    if current_gear <= 0:
        if v < -2.0: return -1
        return 1

    next_gear = current_gear

    # 2. Early upshift under wheelspin (recovery)
    is_wheel_spinning = False
    if isinstance(w, list) and len(w) >= 4:
        front = 0.5 * (float(w[0]) + float(w[1]))
        rear = 0.5 * (float(w[2]) + float(w[3]))
        if front > 10.0 and (rear - front) > 3.5:
            is_wheel_spinning = True
    if is_wheel_spinning and current_gear <= 3 and rpm > (UPSHIFT_RPM * 0.75):
        return min(current_gear + 1, 6)

    # 3. Skip-downshift: find optimal gear for current speed (like heel-and-toe)
    #    If speed is already below the current gear's range, jump straight to the matching gear
    best_down = current_gear
    for g in range(len(gear_v_max) - 1, 0, -1):
        if v > gear_v_max[g - 1] * 0.85:  # 85% to allow some margin
            best_down = g
            break
    # Only skip when RPM is low (out of the power band), prevents G2↔G3 oscillation
    if best_down < current_gear and rpm < UPSHIFT_RPM * 0.65:
        next_gear = best_down

    # 4. Normal up/downshift
    elif rpm >= UPSHIFT_RPM:
        next_gear = current_gear + 1
    elif rpm <= DOWNSHIFT_RPM:
        next_gear = max(current_gear - 1, best_down)  # also consider skip when downshifting

    # 5. Speed floor protection
    if next_gear > 2 and v < 50:
        next_gear = 2
    if next_gear > 1 and v < 25:
        next_gear = 1

    return max(1, min(next_gear, 6))

def compute_pedals(c, S, v_target, urgency, recover):
    """Unified pedal output: three-band throttle by error gap; large gaps not suppressed by urgency."""
    v     = float(S.get('speedX', 0.0))
    angle = abs(float(S.get('angle', 0.0)))
    tp    = abs(float(S.get('trackPos', 0.0)))
    over  = v - v_target
    err   = v_target - v
    maint = 0.10 + 0.08 * urgency     # maintenance throttle: STRAIGHT=0.10, UTURN=0.18

    # ---------- brake ----------
    if over <= 0:
        brake = 0.0
    else:
        brake_k = 44.0 - 18.0 * urgency  # STRAIGHT=44, UTURN=26
        brake_k += getattr(c, "_scene_biases", {}).get("brake_aggression", 0.0)
        brake_k = max(brake_k, 10.0)  # safety: never divide by near-zero
        brake = clamp(over / brake_k, 0.0, 0.92)

    # Brake release rate limit (max 0.08 reduction per frame)
    prev_brake = getattr(c, "_brake_cmd_prev", 0.0)
    if brake < prev_brake:
        brake = max(brake, prev_brake - 0.08)
    c._brake_cmd_prev = brake

    # ---------- accel: three-band ----------
    if brake > 0.40:
        accel = 0.0
    elif brake > 0.18:
        accel = maint * 0.70
    else:
        if err > 12.0:
            accel = 1.0 - 0.06 * urgency          # chase speed: GENTLE≈0.98, SHARP≈0.97
        elif err > 4.0:
            accel = max(maint, 0.68 - 0.18 * urgency)  # converge
        else:
            accel = max(maint, 0.34 - 0.14 * urgency)  # maintain

    # Attitude penalty
    if angle > 0.18:
        accel = min(accel, 0.55)
    # Edge throttle limit
    if tp > 0.90:
        accel = min(accel, 0.45)

    # recover: gentle deceleration
    if recover:
        brake = max(brake, 0.05)
        accel = min(accel, 0.25)
        if tp > 0.6:
            accel = min(accel, 0.12)

    return clamp(accel, 0, 1), clamp(brake, 0, 1)


def grip_coupled_control(c, S, steer_intent, v_target, accel_cmd, brake_cmd):
    v_kmh = float(S.get('speedX', 0.0))
    v = max(0.0, v_kmh / 3.6)  # convert to m/s
    angle = float(S.get('angle', 0.0))
    tp = float(S.get('trackPos', 0.0))
    
    g = 9.81
    MU_BASE = 1.30
    L = 3.0
    MAX_STEER_RAD = 0.45

    # 1. Aero downforce: higher speed → more downforce → higher grip ceiling (key F1 physics).
    # 0.0015 is a downforce coefficient (tunable). Negligible at 80 km/h; adds ~1 G at 250 km/h.
    aero_downforce = 0.0015 * (v * v)
    a_max = (MU_BASE * g) + aero_downforce

    vz = float(S.get('speedZ', 0.0))
    fwd = float(safe_track(S)[9])

    # Crest / rough surface: grip drops sharply (car becomes airborne)
    if abs(vz) > 0.30:
        a_max *= 0.90

    # Very short blind zone at high speed: be conservative
    if fwd < 25 and v_kmh > 120:
        a_max *= 0.86

    # Full spin recovery logic
    if abs(angle) > 1.0:
        steer_out = clamp(-0.6 * angle - 0.4 * tp, -1.0, 1.0)
        return steer_out, 0.0, max(brake_cmd, 0.35), min(v_target, 60.0)

    steer_in = clamp(steer_intent, -1.0, 1.0)
    delta = steer_in * MAX_STEER_RAD

    # Compute lateral demand
    a_lat = (v * v / max(1e-3, L)) * abs(__import__("math").tan(delta))
    lat_ratio = clamp(a_lat / max(1e-6, a_max), 0.0, 2.0)

    # Lateral demand exceeds physics limit → soft-clip steer
    if lat_ratio > 1.0:
        scale = 0.95 / lat_ratio
        steer_in *= scale
        delta = steer_in * MAX_STEER_RAD
        a_lat = (v * v / max(1e-3, L)) * abs(__import__("math").tan(delta))
        lat_ratio = clamp(a_lat / max(1e-6, a_max), 0.0, 2.0)

    # 2. Longitudinal budget (Friction Circle)
    budget = 1.0 - lat_ratio * lat_ratio
    lon_allow = (budget ** 0.5) if budget > 0 else 0.0

    # Back-derive "grip speed ceiling" from the budget
    tan_abs = abs(__import__("math").tan(delta))
    if tan_abs < 1e-4:
        v_limit_grip = 999.0
    else:
        v2 = (0.95 * a_max) * L / tan_abs
        v_limit_grip = (v2 ** 0.5) * 3.6  # back to km/h

    # 3. Core throttle control (replaces original TC)
    # Map remaining friction circle budget (lon_allow) to throttle ceiling.
    # Exponent smoothing (** 1.2) makes throttle pickup at corner exit more progressive.
    cap = 0.05 + 0.95 * (lon_allow ** 1.2)
    accel_out = min(clamp(accel_cmd, 0.0, 1.0), cap)
    brake_out = min(clamp(brake_cmd, 0.0, 1.0), cap)

    # 4. Extra anti-spin for slow tight corners (low gears)
    MAINT = 0.12
    steer_mag = abs(steer_in)

    _spin_th = 0.85 + getattr(c, "_scene_biases", {}).get("traction_tol", 0.0)
    if lat_ratio > _spin_th:
        accel_out = min(accel_out, 0.30)
    if lat_ratio > _spin_th + 0.10:
        accel_out = min(accel_out, MAINT)

    # Bad body attitude (yaw angle too large)
    if abs(angle) > 0.25:
        accel_out = min(accel_out, 0.25)
    if abs(angle) > 0.35:
        accel_out = min(accel_out, 0.0)  # attitude critical — lift completely

    # Forward distance speed cap (so vt2 can also see upcoming corners, not just v1)
    if fwd < 120:
        v_fwd_grip = math.sqrt(2.0 * A_BRAKE * max(fwd, 5.0)) * 3.6
        v_limit_grip = min(v_limit_grip, v_fwd_grip)

    v_target2 = min(v_target, v_limit_grip)  # tightest cap wins

    return steer_in, accel_out, brake_out, v_target2

def kink_attack_line(c, S):
    """
    Returns target trackPos during kink window.
    Positive trackPos means car is to the right of center.
    For a LEFT kink, you want to be on the RIGHT before turn (outside line).
    For a RIGHT kink, you want to be on the LEFT.
    """
    tp = float(S.get('trackPos', 0.0))
    v  = float(S.get('speedX', 0.0))

    # direction from detector: +1 left kink, -1 right kink
    kdir = getattr(c, "_kink_dir", 0.0)
    if kdir == 0.0:
        return 0.0  # fallback: aim center

    # outside line target magnitude
    # faster => allow more offset, but keep safe
    mag = 0.18 + 0.0012 * max(0.0, v - 120.0)   # ~0.18..0.30
    mag = clamp(mag, 0.18, 0.32)

    # left kink => go right (positive), right kink => go left (negative)
    target = -kdir * mag
    return clamp(target, -0.35, 0.35)


# ================= MAIN DRIVE FUNCTION =================

def drive_model_step(c, S):
    """
    Unified drive model:
    - compute segment + steering intent
    - compute v_target/v_limit + accel/brake intent
    - run attack overrides (optional)
    - apply grip_coupled_control to couple steer/accel/brake with friction budget
    - traction control
    Returns dict: {'steer','accel','brake','gear', ...debug fields...}
    """
    R_out = {}

    # --- Short-term rolling buffer (first-time init) ---
    if not hasattr(c, "_hist_buf"):
        from collections import deque
        c._hist_buf = {k: deque(maxlen=20) for k in
                       ("slip", "trackPos", "steer", "accel", "brake", "dist")}

    # (optional) one-time schema dump
    if not hasattr(c, "_printed_schema"):
        c._printed_schema = True
        for k in sorted(S.keys()):
            v = S[k]
            if isinstance(v, list):
                print(k, "list len", len(v), "sample", v[:3])
            else:
                print(k, type(v).__name__, v)

    # 1) compute acceleration (km/h/s)
    a_kmhps = get_accel_kmhps(c, S)

    # 2) classify segment — v2: sensor curvature + EMA + hysteresis, no speed dependency
    turn, direction, slope, forward, left, right, curve_abs = classify_segment(S, c)

    # 3) Continuous urgency + recover (computed once at outer level, shared by steer/pedals)
    urgency = compute_urgency(turn, curve_abs, forward)
    # Heavy SHARP: 80° acute corner sits between SHARP/HAIRPIN, needs extra conservatism
    v = float(S.get('speedX', 0.0))
    heavy_sharp = v > 75 and forward < 32 and  curve_abs > 0.18
    if heavy_sharp:
        urgency = min(1.0, urgency + 0.15)
    recover = detect_recover(c, S, forward)

    # steering = PD feedback + look-ahead turn-in bias
    steer_fb = calculate_steering(c, S, urgency=urgency, recover=recover)
    if turn == "STRAIGHT":
        turnin_bias = 0.0
    else:
        turnin_bias = compute_turn_in_bias(S, c, direction, forward, curve_abs, urgency)
    # Scene: turn_in_scale (SHARP only)
    turnin_bias *= (1.0 + getattr(c, "_scene_biases", {}).get("turn_in_scale", 0.0))
    # Lock out opposite-sign bias: turn-in bias must not oppose the PD output (prevents pre-corner jitter)
    if turnin_bias * steer_fb < 0:
        turnin_bias = 0.0
    steer_intent = clamp((steer_fb + turnin_bias) * (1.0 + 0.20 * urgency), -1.0, 1.0)

    v = float(S.get('speedX', 0.0))
    tp_abs = abs(float(S.get('trackPos', 0.0)))

    # ---------- LAUNCH CONTROL ----------
    dist_raced = float(S.get('distRaced', 99999.0))
    lap_time = float(S.get('curLapTime', 99999.0))

    if v < 55.0 and (dist_raced < 80.0 or lap_time < 6.0):
        tp = float(S.get('trackPos', 0.0))
        ang = float(S.get('angle', 0.0))
        R_out['steer'] = clamp(ang * 0.8 - tp * 0.10, -0.25, 0.25)
        R_out['gear'] = shift_gears(S)
        R_out['brake'] = 0.0
        R_out['accel'] = 1.0
        R_out['_dbg'] = (turn, forward, curve_abs, None, None, "LAUNCH", None)
        return R_out

    # ---------- EDGE GUARD ----------
    if tp_abs > 1.05 and v > 35 and forward < 35:
        tp = float(S.get('trackPos', 0.0))
        ang = float(S.get('angle', 0.0))
        R_out['steer'] = clamp(-tp * 1.0 - ang * 0.4, -1.0, 1.0)
        R_out['accel'] = 0.0
        R_out['brake'] = 0.7 if v > 60 else 0.35
        R_out['gear'] = shift_gears(S)
        R_out['_dbg'] = (turn, forward, curve_abs, None, None, "EDGE", None)
        return R_out

    # ---------- S-BEND / KINK detector ----------
    now = time.time()
    track = safe_track(S)
    fCw = weighted_front_sector(track)
    Lw, Rw = weighted_side_sectors(track)
    asym = (Lw - Rw) / max(1.0, fCw)
    prev = getattr(c, "_asym_s", 0.0)
    asym_s = 0.75 * prev + 0.25 * asym
    c._asym_s = asym_s
    prev_sign = getattr(c, "_asym_sign", 0)
    sign = 1 if asym_s > 0.02 else (-1 if asym_s < -0.02 else 0)
    if sign != 0:
        c._asym_sign = sign
    v = float(S.get('speedX', 0.0))
    ang_abs = abs(float(S.get('angle', 0.0)))
    cand = (v > 120 and fCw > 45 and ang_abs < 0.10 and abs(asym_s) > 0.08)
    if cand and prev_sign != 0 and sign != 0 and (sign != prev_sign):
        c._s_until = now + 0.75
        c._s_phase = 0
        c._s_dir1 = prev_sign
        c._s_dir2 = sign

    # --- KINK detector (only checked when S-bend not active) ---
    if not (getattr(c, "_s_until", 0.0) > now):
        kink_cand = (
            v > 140
            and 60 < fCw < 160
            and 0.04 < abs(asym_s) < 0.12
            and curve_abs < 0.05
            and ang_abs < 0.04
            and tp_abs < 0.12
            and turn not in ("SHARP", "HAIRPIN", "UTURN")
        )
        if kink_cand and not (getattr(c, "_kink_until", 0.0) > now):
            _kink_dur = 0.40 + 0.15 * clamp((v - 140) / 40, 0.0, 1.0)
            _kink_dur += 0.10 * clamp((100 - forward) / 60, 0.0, 1.0)
            c._kink_until = now + clamp(_kink_dur, 0.20, 0.35)
            c._kink_dir = 1.0 if asym_s > 0 else -1.0
            c._kink_asym = abs(asym_s)

    # ---------- v1: pure geometry safety net (no steer penalty — that's v2's job) ----------
    v1_ceiling = clamp(
        min(base_target_speed(turn, slope),
            corner_speed_limit(curve_abs, forward, slope)),
        60, TARGET_SPEED_STRAIGHT
    )

    # heavy SHARP extra speed reduction (80° sharp corner, between SHARP and HAIRPIN)
    if heavy_sharp:
        _hs_drop = 15.0 + 10.0 * clamp((curve_abs - 0.20) / 0.10, 0.0, 1.0)
        v1_ceiling = max(50.0, v1_ceiling - _hs_drop)

    # ---------- vt2 probe: independent physics probe (uses max ceiling, determines tyre limit internally) ----------
    _, _, _, vt2_probe = grip_coupled_control(
        c, S, steer_intent, TARGET_SPEED_STRAIGHT, 0.5, 0.0
    )

    # v_target: take the tighter of v1/v2, but never below the floor
    v_floor = 25 if turn == "UTURN" else 35
    v_target = max(min(v1_ceiling, vt2_probe), v_floor)

    # recover: soft speed reduction
    if recover:
        v_target = min(v_target, v * 0.82)

    # ---------- Scene resolution ----------
    scene = resolve_scene(c, S, turn, urgency, forward, recover)

    # ---------- Scene bias injection ----------
    scene_biases = {}
    provider = getattr(c, "_scene_provider", None)
    if provider is not None:
        from granite_policy.summary_builder import build_scene_summary, build_memory_context
        memory_ctx = build_memory_context(scene, turn)
        state_summary = build_scene_summary(
            c, S, scene, turn, direction, forward,
            curve_abs, urgency, v_target, scene or "CRUISE", recover,
            memory_ctx=memory_ctx
        )
        scene_biases = provider.get_biases(scene, state_summary)
    c._scene_biases = scene_biases
    b = scene_biases

    # Scene: v_target bias (SHARP: entry_speed_bias, UTURN: safety_bias)
    v_target += b.get("entry_speed_bias", 0.0) + b.get("safety_bias", 0.0)
    v_target = clamp(v_target, v_floor, TARGET_SPEED_STRAIGHT)

    # ---------- corner bias (attack heuristics, continuous) ----------
    exit_fwd_th = 75 + b.get("exit_delay", 0.0)     # Scene: UTURN exit_delay
    trail, brake_floor, exit_accel, steer_ease = compute_corner_bias(
        S, steer_intent, urgency, forward, exit_fwd_th=exit_fwd_th
    )
    # Scene: bias on corner_bias outputs
    trail = clamp(trail + b.get("trail_bias", 0.0), 0.75, 1.0)
    brake_floor = clamp(brake_floor + b.get("late_brake_bias", 0.0), 0.0, 0.65)
    exit_accel = clamp(exit_accel + b.get("exit_throttle_bias", 0.0)
                       + b.get("exit_boost", 0.0), 0.0, 0.50)
    steer_ease = clamp(steer_ease + b.get("steer_unwind", 0.0), 0.65, 1.0)
    steer_intent *= steer_ease                      # unwind steering on exit
    # ---------- heavy_sharp injection ----------
    if heavy_sharp:
        steer_intent *= 1.08       # steer earlier
        brake_floor = max(brake_floor, 0.18)
    steer_intent = clamp(steer_intent, -1.0, 1.0)
    if abs(steer_intent) < 0.015 and v > 80:
        steer_intent = 0.0

    # ---------- unified pedals (single writer) ----------
    accel_cmd, brake_cmd = compute_pedals(c, S, v_target, urgency, recover)

    # apply bias
    brake_cmd = max(brake_cmd, brake_floor)         # safety floor
    brake_cmd *= trail                              # trail shaping
    if brake_cmd < 0.05:
        _steer_gate = clamp((0.40 - abs(steer_intent)) / 0.20, 0.0, 1.0)
        accel_cmd = min(1.0, accel_cmd + exit_accel * 0.25 * _steer_gate)

    # mode semantics
    if recover:
        mode = "RECOVER"
    elif scene is not None:
        mode = scene
    elif turn in ("UTURN", "HAIRPIN"):
        mode = turn
    else:
        mode = "CRUISE"

    # ---------- S-bend soft adjustment (kept; modulates magnitude only, does not override steer) ----------
    s_until = getattr(c, "_s_until", 0.0)
    if s_until > now:
        entry = 0.25 + b.get("transition_phase", 0.0)  # Scene: S_BEND phase offset
        if not hasattr(c, "_s_t0") or c._s_t0 is None:
            c._s_t0 = now
        t = now - c._s_t0
        if t < entry:
            accel_cmd = min(accel_cmd, 0.25 + b.get("throttle_patience", 0.0))
            brake_cmd = max(brake_cmd, 0.06)
        else:
            brake_cmd = 0.0
            accel_cmd = max(accel_cmd, 0.38)
        mode = "S_BEND"
    else:
        c._s_t0 = None

    # Scene: KINK micro_lift
    if getattr(c, "_kink_until", 0.0) > now:
        #accel_cmd = max(0.0, accel_cmd - b.get("micro_lift", 0.0))
        pass


    # anti-stall
    if v < 40.0 and tp_abs < 1.0:
        brake_cmd = 0.0
        accel_cmd = max(accel_cmd, 0.7)

    # --- pedal blending ---
    if brake_cmd > 0.10:
        accel_cmd = min(accel_cmd, 0.03)
    elif brake_cmd > 0.04:
        accel_cmd = min(accel_cmd, 0.18)

    # ---------- Final grip coupling (single execution writer) ----------
    steer_out, accel_out, brake_out, _ = grip_coupled_control(
        c, S, steer_intent, v_target, accel_cmd, brake_cmd
    )

    # ---------- Traction control ----------
    accel_out = traction_control(S, accel_out)

    # --- short-term history buffer fill ---
    _w = S.get('wheelSpinVel', [0, 0, 0, 0])
    _slip = (_w[2] + _w[3]) - (_w[0] + _w[1]) if isinstance(_w, list) and len(_w) >= 4 else 0.0
    _hb = c._hist_buf
    _hb["slip"].append(_slip)
    _hb["trackPos"].append(float(S.get('trackPos', 0.0)))
    _hb["steer"].append(steer_out)
    _hb["accel"].append(accel_out)
    _hb["brake"].append(brake_out)
    _hb["dist"].append(float(S.get('distRaced', 0.0)))

    # ---------- Output ----------
    R_out['steer'] = steer_out
    R_out['accel'] = accel_out
    R_out['brake'] = brake_out
    R_out['gear'] = shift_gears(S)
    R_out['_dbg'] = (turn, forward, curve_abs, vt2_probe, v_target, mode, scene)
    #                                           ^^^        ^^^
    #                               physics ceiling (probe)  actual target (v5 unified)

    return R_out

def drive_modular(c):
    S, R = c.S.d, c.R.d

    out = drive_model_step(c, S)

    # assign actions (unified output)
    R['steer'] = out.get('steer', 0.0)
    R['accel'] = out.get('accel', 0.0)
    R['brake'] = out.get('brake', 0.0)
    R['gear']  = out.get('gear', shift_gears(S))

    # --- DEBUG LOG (2Hz) ---
    # 3. parse debug info for commentary
    # order must match the _dbg tuple returned by drive_model_step
    now = time.time()
    director.check_and_send(S, R, now)
    if not hasattr(c, "_dbg_t"):
        c._dbg_t = now

    if now - c._dbg_t >= 0.5:
        c._dbg_t = now
        v = float(S.get('speedX', 0.0))
        ang = float(S.get('angle', 0.0))
        tp  = float(S.get('trackPos', 0.0))
        fwd = float(safe_track(S)[9])

        turn, _, _, vt2, vl, mode, sc = out.get('_dbg', ("NA", 0, 0, None, None, "NA", None))
        gear = int(S.get('gear', 0))
        rpm = float(S.get('rpm', 0.0))
        # print(f"[DBG] mode={mode:7s} v={v:6.1f} fwd={fwd:6.1f} ang={ang:+.3f} tp={tp:+.3f} "
        #       f"turn={turn:8s} sc={sc or '-':8s} steer={R['steer']:+.3f} acc={R['accel']:.2f} br={R['brake']:.2f} "
        #       f"vt2={vt2 if vt2 is not None else 'NA'} vl={vl if vl is not None else 'NA'} "
        #       f"G{gear} rpm={rpm:.0f}")
        
    



# ================= MAIN LOOP =================
if __name__ == "__main__":
    C = Client(p=3001)
    for step in range(C.maxSteps, 0, -1):
        C.get_servers_input()
        drive_modular(C)
        C.respond_to_server()
    C.shutdown()



