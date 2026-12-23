#!/usr/bin/env python

import time, logging, json
from pathlib import Path
import dpsd_run
import aug_sfutils as sf

fmt = logging.Formatter('%(asctime)s | %(name)s | %(levelname)s: %(message)s', '%H:%M:%S')
hnd = logging.StreamHandler()
hnd.setFormatter(fmt)
logger = logging.getLogger('DPSDon')
logger.addHandler(hnd)
logger.setLevel(logging.INFO)

dpsd_dir = Path(__file__).resolve().parent
f_json = dpsd_dir / 'settings/shot.json'
with open(f_json) as fjson:
    setup_d = json.load(fjson)

hour = 0
while (hour < 19):
    loctime = time.localtime(time.time())
    hour = loctime[3]
    logger.info('Waiting for next shot')
    logger.info('ctrl+c to terminate the script')

    lastshot = sf.wait4shot()
#    lastshot = sf.wait4nextShot()
    try:
        nsp = sf.SFREAD(lastshot, 'NSP')
        if nsp.status:
            logger.warning('NSP shotfile for shot %d exists already, writing no new shotfile', nsp.shot)
        else:
            setup_d['io']['shot'] = lastshot
            dp1 = dpsd_run.DPSD(setup_d)
            if dp1.status:
                dp1.sfwrite()
            setup_d['io']['shot'] = lastshot - 1
            dp2 = dpsd_run.DPSD(setup_d)
            if dp2.status:
                dp2.sfwrite()
    except Exception:
        logger.error('Problems writing shotfile for #%d', lastshot)

    time.sleep(60)

