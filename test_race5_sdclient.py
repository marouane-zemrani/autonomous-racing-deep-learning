"""Visual CNN test via gym_donkeycar SDClient.
Start DonkeySim on its menu before each run.
Uses the original ModelDriver and checkpoint without changing the model.
"""
import argparse
import base64
from collections import Counter
import csv
from datetime import datetime
from io import BytesIO
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
from gym_donkeycar.core.sim_client import SDClient
from config import CAMERA, HOST, PORT


class CameraClient(SDClient):
    def __init__(self, host, port):
        self.lock = threading.Lock()
        self.changed = threading.Event()
        self.loaded = threading.Event()
        self.need_config = threading.Event()
        self.counts = Counter()
        self.latest = None
        self.seq = 0
        super().__init__(host, port, poll_socket_sleep_time=0.01)

    def on_msg_recv(self, packet):
        kind = packet.get('msg_type', '(sans type)')
        with self.lock:
            self.counts[kind] += 1
            if kind == 'telemetry':
                self.seq += 1
                self.latest = (self.seq, time.monotonic(), packet)
        if kind == 'car_loaded':
            self.loaded.set()
        elif kind == 'need_car_config':
            self.need_config.set()
        self.changed.set()

    def send_msg(self, kind, **fields):
        self.send_now(json.dumps({'msg_type': kind, **fields}))

    def configure(self):
        self.send_msg('racer_info', racer_name='Marouane', car_name='CNN test',
                      bio='', country='Morocco', guid='race5-test')
        time.sleep(0.2)
        self.send_msg('car_config', body_style='car01', body_r='255',
                      body_g='0', body_b='255', car_name='CNN test', font_size='100')
        time.sleep(0.2)
        self.send_msg('cam_config', **{k: str(v) for k, v in CAMERA.items()})
        # No secondary camera or lidar configuration: see SETUP_NOTES.md.
        time.sleep(0.2)

    def action(self, steering=0., throttle=0., brake=1.):
        self.send_msg('control', steering=f'{steering:.6f}',
                      throttle=f'{throttle:.6f}', brake=f'{brake:.6f}')

    def snapshot(self):
        with self.lock:
            return self.latest

    def report(self):
        with self.lock:
            return dict(self.counts)

    def check_connection(self):
        if getattr(self, 'aborted', False):
            raise RuntimeError('SDClient: connection interrupted')


def decode(packet):
    if not packet.get('image'):
        raise ValueError('Telemetry without image')
    with Image.open(BytesIO(base64.b64decode(packet['image']))) as im:
        return np.array(im.convert('RGB'))


def speed_of(packet):
    speed = float(packet['speed'])
    if not math.isfinite(speed):
        raise ValueError('Non-finite speed')
    return speed


def start(client, scene):
    time.sleep(1.)
    client.loaded.clear()
    client.need_config.clear()
    client.send_msg('load_scene', scene_name=scene)
    print('Loading track:', scene, flush=True)
    end = time.monotonic() + 15
    configured_early = False
    while not client.loaded.is_set() and time.monotonic() < end:
        client.check_connection()
        if client.need_config.is_set() and not configured_early:
            client.need_config.clear()
            client.configure()
            configured_early = True
        client.loaded.wait(0.05)
    if not client.loaded.is_set():
        print('car_loaded not received; trying explicit configuration.', flush=True)
    else:
        print('car_loaded received.', flush=True)
    client.need_config.clear()
    client.configure()
    print('Camera configuration sent:', CAMERA, flush=True)
    before = client.snapshot()
    seen = before[0] if before else 0
    client.action()
    expected = (int(CAMERA['img_h']), int(CAMERA['img_w']), 3)
    end = time.monotonic() + 15
    last_issue = 'No new telemetry'
    last_report = 0.
    while time.monotonic() < end:
        client.check_connection()
        if client.need_config.is_set():
            client.need_config.clear()
            client.configure()
            client.action()
        item = client.snapshot()
        if item and item[0] != seen:
            seen, _, packet = item
            try:
                image = decode(packet)
                speed = speed_of(packet)
                if image.shape == expected:
                    print(f'CAMERA OK: {image.shape} | speed={speed:.3f}', flush=True)
                    print('Telemetry fields:', sorted(packet.keys()), flush=True)
                    return item
                last_issue = f'Image received {image.shape}, expected {expected}'
            except (ValueError, KeyError, TypeError, OSError) as exc:
                last_issue = str(exc)
            client.action()
        if time.monotonic() - last_report >= 2:
            print('Waiting:', last_issue, '| messages:', client.report(), flush=True)
            last_report = time.monotonic()
        client.changed.wait(0.05)
        client.changed.clear()
    raise RuntimeError('Camera not valid after 15 s: ' + last_issue)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', default='roboracingleague_1')
    p.add_argument('--model', default='models/race5.pt')
    p.add_argument('--seconds', type=float, default=60.)
    p.add_argument('--speed-scale', type=float, default=1.)
    p.add_argument('--smooth', type=float, default=0.)
    p.add_argument('--check-camera', action='store_true', help='Check camera without driving')
    args = p.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or not 0 < args.speed_scale <= 1 or not 0 <= args.smooth < 1:
        p.error('seconds > 0, speed-scale in (0,1], smooth in [0,1)')
    driver = None
    if not args.check_camera:
        from model import ModelDriver
        driver = ModelDriver(args.model, args.speed_scale, args.smooth)
        print('Model loaded:', args.model, flush=True)
    client = None
    try:
        client = CameraClient(HOST, PORT)
        first = start(client, args.scene)
        if args.check_camera:
            print('CAMERA TEST PASSED (no driving).', flush=True)
            return 0
        folder = Path('logs')
        folder.mkdir(exist_ok=True)
        path = folder / f"sdclient_{datetime.now():%Y%m%d_%H%M%S}.csv"
        print('CNN + speed driving. No automatic resets. CTRL+C to stop.', flush=True)
        print('Log:', path, flush=True)
        expected = (int(CAMERA['img_h']), int(CAMERA['img_w']), 3)
        begin = time.monotonic()
        last_frame = begin
        last_print = begin - 2
        seq = first[0] - 1
        n = 0
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['frame', 'wall_seconds', 'sim_time', 'speed', 'v_target',
                             'steering', 'throttle', 'brake', 'cte_sim', 'hit', 'inference_ms', 'skipped'])
            while time.monotonic() - begin < args.seconds:
                client.check_connection()
                item = client.snapshot()
                if item is None or item[0] <= seq:
                    if time.monotonic() - last_frame > 2:
                        raise RuntimeError('No telemetry for 2 seconds')
                    client.changed.wait(0.02)
                    client.changed.clear()
                    continue
                new_seq, received, packet = item
                if time.monotonic() - received > 2:
                    raise RuntimeError('Stale image')
                skipped = max(0, new_seq - seq - 1)
                seq = new_seq
                last_frame = time.monotonic()
                image = decode(packet)
                if image.shape != expected:
                    raise RuntimeError(f'Resolution changed: {image.shape}')
                speed = speed_of(packet)
                t0 = time.perf_counter()
                steering, throttle, brake, target = map(float, driver.act(image, speed))
                ms = 1000 * (time.perf_counter() - t0)
                if not all(map(math.isfinite, (steering, throttle, brake, target))):
                    raise RuntimeError('Non-finite model output')
                if not (-1 <= steering <= 1 and 0 <= throttle <= 1 and 0 <= brake <= 1):
                    raise RuntimeError('Control outside valid range')
                client.action(steering, throttle, brake)
                n += 1
                writer.writerow([n, round(time.monotonic()-begin, 3), packet.get('time'), speed,
                                 target, steering, throttle, brake, packet.get('cte'),
                                 packet.get('hit'), round(ms, 3), skipped])
                if time.monotonic() - last_print >= 2:
                    print(f't={time.monotonic()-begin:.1f}s | speed={speed:.2f} | target={target:.2f} | '
                          f'steer={steering:+.3f} | throttle={throttle:.3f} | brake={brake:.3f}', flush=True)
                    f.flush()
                    last_print = time.monotonic()
        print(f'Test complete: {n} commands. No lap counting.', flush=True)
        return 0
    except KeyboardInterrupt:
        print('Test interrupted.')
        return 130
    except Exception as exc:
        print('ERROR:', exc, flush=True)
        return 1
    finally:
        if client is not None:
            print('Messages received:', client.report(), flush=True)
            try:
                client.action()
                time.sleep(0.2)
            except Exception:
                pass
            try:
                client.stop()
            except Exception:
                pass


if __name__ == '__main__':
    raise SystemExit(main())
