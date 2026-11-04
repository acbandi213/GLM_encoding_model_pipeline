"""Read imaging parameters and per-frame times from Bruker (Prairie View) XML files.

Frame times: each acquisition (TSeries folder) has a <Sequence time="HH:MM:SS.fffffff"> start
and per-frame relativeTime. The session clock is t = 0 at the first frame of the first
acquisition; acquisitions are stitched with their real start times, so the ~10 s gaps
between them are kept. Folder names carry a stale template date: never parse them.
"""
import datetime as dt
import xml.etree.ElementTree as ET

import numpy as np


def _clock(s):
    h, m, rest = s.split(':')
    sec = float(rest)
    return dt.timedelta(hours=int(h), minutes=int(m), seconds=sec)


def read_acquisition(xml_path):
    """One TSeries: wall-clock date, sequence start, frame relativeTimes, state values."""
    date = None
    seq_time = None
    rel = []
    state = {}
    for event, el in ET.iterparse(xml_path, events=('start', 'end')):
        if event == 'start' and el.tag == 'PVScan':
            date = dt.datetime.strptime(el.attrib['date'], '%m/%d/%Y %I:%M:%S %p')
        elif event == 'start' and el.tag == 'Sequence' and seq_time is None:
            seq_time = el.attrib['time']
        elif event == 'end' and el.tag == 'Frame':
            rel.append(float(el.attrib['relativeTime']))
            el.clear()
        elif event == 'end' and el.tag == 'PVStateShard' and not state:
            # first (global) state shard: scalar values plus indexed ones
            for v in el.findall('PVStateValue'):
                key = v.attrib['key']
                if 'value' in v.attrib:
                    state[key] = v.attrib['value']
                else:
                    state[key] = {iv.attrib.get('index'): iv.attrib.get('value')
                                  for iv in v.findall('IndexedValue')}
    start = dt.datetime.combine(date.date(), dt.time()) + _clock(seq_time)
    return dict(start=start, relative_times=np.asarray(rel), state=state)


def session_frame_times(xml_paths):
    """Per-frame timestamps (s from first frame) over all acquisitions, the session start
    datetime (naive, local), and the per-acquisition frame counts and imaging state."""
    acqs = [read_acquisition(p) for p in xml_paths]
    t0 = acqs[0]['start']
    times = np.concatenate([(a['start'] - t0).total_seconds() + a['relative_times'] for a in acqs])
    assert np.all(np.diff(times) > 0), 'frame times are not increasing across acquisitions'
    return dict(start=t0, times=times, n_frames=[len(a['relative_times']) for a in acqs],
                state=acqs[0]['state'])


def imaging_parameters(state, times):
    """The handful of optics values NWB wants, from the first acquisition's state.
    The frame period comes from the measured frame times: the global-state framePeriod
    (0.0650 s) is the configured value, the frames actually came every ~0.0662 s."""
    fp = float(np.median(np.diff(times)))
    um = state.get('micronsPerPixel', {})
    return dict(
        frame_period=fp,
        imaging_rate=1.0 / fp,
        excitation_lambda=float(state['laserWavelength']['0']),
        objective=f"{state.get('objectiveLens')} (NA {state.get('objectiveLensNA')})",
        optical_zoom=float(state['opticalZoom']),
        microns_per_pixel=(float(um['XAxis']), float(um['YAxis'])),
        pixels=(int(state['linesPerFrame']), int(state['pixelsPerLine'])),
        laser_power=state.get('laserPower', {}).get('0'),
    )
