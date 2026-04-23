markdown# AI Racing Commentary Bot

This project provides a TORCS-based AI racing setup with a Python driver entry point for running the car through the SCR server interface.  
The main practical workflow is:

1. Download and install the TORCS simulator from the IBM / AI Racing setup materials
2. Launch TORCS and configure a race
3. Select `scr_server 1` as the AI-controlled driver
4. Run `torcs_jm_par.py` from this project

This repository includes legacy Gym-TORCS-related code, but for this project the main script to run is:

```text
torcs_jm_par.py
```

## Prerequisites

Before using this project, make sure you have:

- Access to the IBM / AI Racing setup materials
- Downloaded the TORCS package from the provided IBM setup link
- Python installed on your machine
- A Windows environment for the setup described below

The instructions in this README assume a Windows setup.

## Recommended Folder Layout

After downloading and extracting the TORCS package, your folders should look like this:
C:
└── torcs
├── gym_torcs
└── torcs\

Where:

- `C:\torcs\torcs\` contains the TORCS simulator
- `C:\torcs\gym_torcs\` contains this Python project

## Installation and Setup

### Step 1: Download TORCS

Download the TORCS package from the IBM / AI Racing setup materials.

After extraction, place the folders so that:

- the simulator is in: `C:\torcs\torcs\`
- this repository is in: `C:\torcs\gym_torcs\`

### Step 2: Launch the TORCS simulator

Go to:
C:\torcs\torcs\

and run:
wtorcs.exe

### Step 3: Configure a race

Inside the TORCS GUI:

1. Open: `Race -> Quick Race -> Configure Race`
2. Choose any track you want
3. In the driver list, you **must** select: `scr_server 1`  
   This is the AI-controlled car used by the Python client.
4. Optionally add other drivers if needed
5. Start the race by clicking: `New Race`

### Step 4: Run the AI driver

While TORCS is open and waiting at the race screen, open PowerShell or Command Prompt and navigate to this project folder:

```powershell
cd C:\torcs\gym_torcs
```

Then run:

```powershell
python torcs_jm_par.py
```

If everything is configured correctly, the AI driver should connect to TORCS and begin controlling the car.

## Quick Start

If the folders are already in the correct place, the shortest startup procedure is:

1. Launch: `C:\torcs\torcs\wtorcs.exe`
2. In TORCS: go to `Race -> Quick Race -> Configure Race`, choose a track, select `scr_server 1`, click `New Race`
3. In a terminal:
```powershell
   cd C:\torcs\gym_torcs
   python torcs_jm_par.py
```

## Main Entry Point

The main script for this project is:
torcs_jm_par.py

This script connects to TORCS using the SCR server interface, receives telemetry, computes control actions, and sends commands back to the simulator in real time.

## What the Driver Does

The Python driver typically performs the following loop:

1. Receive sensor data from TORCS
2. Process telemetry such as:
   - speed
   - angle
   - track position
   - wheel / car state information
3. Compute driving actions such as:
   - steering
   - throttle
   - brake
   - gear changes
4. Send commands back to TORCS
5. Repeat continuously during the race

## Project Structure

A typical layout in this repository may include:
gym_torcs/
├── commentarysys/
├── granite_policy/
├── torcs_jm_par.py
├── gym_torcs.py
├── snakeoil3_gym.py
├── sample_agent.py
├── example_experiment.py
└── README.md

Important files and folders:

- **`torcs_jm_par.py`** — Main runnable driver script for this project
- **`commentarysys/`** — Commentary-related system code and modules
- **`granite_policy/`** — Supporting logic / policy-related code
- `gym_torcs.py`, `snakeoil3_gym.py`, `sample_agent.py`, `example_experiment.py` — Legacy or auxiliary Gym-TORCS-related files

## Troubleshooting

### The car does not move

Make sure:

- TORCS is already running
- the race has been started
- `scr_server 1` is selected
- `torcs_jm_par.py` is running from the correct folder

### The script cannot connect to TORCS

Check that:

- TORCS is open and currently at the race screen
- `scr_server 1` is enabled
- the Python script is started after TORCS is ready
- local firewall or port settings are not blocking the connection

### The wrong driver is selected

If the AI does not take control, go back to:
Race -> Quick Race -> Configure Race

and confirm that `scr_server 1` is selected as the AI-controlled driver.

### Folder structure problems

Make sure your paths really look like this:
C:\torcs\torcs
C:\torcs\gym_torcs\

If the folders are nested differently, the instructions above may not work as expected.
