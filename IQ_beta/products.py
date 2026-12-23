"""
IQ_beta/products.py

Registry of moment products the "Open I/Q File (Beta)" dialog can render,
grouped for display and tagged with whether they require dual-pol data.

Default output field names follow the convention requested for GURT's I/Q
Beta feature:
    DBZHC / DBZVC     — reflectivity, horizontal / vertical
    VEL               — velocity
    NCP               — normalized coherent power
    SNRHC / SNRVC     — signal-to-noise ratio, horizontal / vertical
    DBMHC / DBMVC     — received power, horizontal / vertical
    WIDTH             — spectrum width
    ZDR / PHIDP / RHOHV — polarimetric products

Every product is one of the moments computed by iq_moments.compute_moments
(the 'moment' key); VEL is the H-channel pulse-pair velocity (unfolded with
the stagger table for staggered-PRT data), NCP = |R1| / R0.
"""

PRODUCT_SPECS = [
    dict(key='dbz_h', moment='DBZ', group='Reflectivity', label='Reflectivity (Horizontal)',
         default_name='DBZHC', dual_pol_required=False, default_checked=True),
    dict(key='dbz_v', moment='DBZV', group='Reflectivity', label='Reflectivity (Vertical)',
         default_name='DBZVC', dual_pol_required=True, default_checked=False),

    dict(key='vel', moment='VEL', group='Velocity', label='Velocity',
         default_name='VEL', dual_pol_required=False, default_checked=True),
    dict(key='width', moment='WIDTH', group='Velocity', label='Spectrum Width',
         default_name='WIDTH', dual_pol_required=False, default_checked=False),

    dict(key='snr_h', moment='SNR', group='Signal Quality', label='SNR (Horizontal)',
         default_name='SNRHC', dual_pol_required=False, default_checked=False),
    dict(key='snr_v', moment='SNRV', group='Signal Quality', label='SNR (Vertical)',
         default_name='SNRVC', dual_pol_required=True, default_checked=False),
    dict(key='dbm_h', moment='DBM', group='Signal Quality', label='DBM (Horizontal)',
         default_name='DBMHC', dual_pol_required=False, default_checked=False),
    dict(key='dbm_v', moment='DBMV', group='Signal Quality', label='DBM (Vertical)',
         default_name='DBMVC', dual_pol_required=True, default_checked=False),
    dict(key='ncp', moment='NCP', group='Signal Quality', label='Normalized Coherent Power (NCP)',
         default_name='NCP', dual_pol_required=False, default_checked=False),

    # second-trip products: only produced for phase-coded data (iq --phase-code); not part of `--products all`
    dict(key='dbz_2', moment='DBZ2', group='Phase coded (second trip)', label='Reflectivity, second trip',
         default_name='DBZ2', dual_pol_required=False, default_checked=False, coded=True),
    dict(key='vel_2', moment='VEL2', group='Phase coded (second trip)', label='Velocity, second trip',
         default_name='VEL2', dual_pol_required=False, default_checked=False, coded=True),
    dict(key='width_2', moment='WIDTH2', group='Phase coded (second trip)', label='Spectrum width, second trip',
         default_name='WIDTH2', dual_pol_required=False, default_checked=False, coded=True),
    dict(key='snr_2', moment='SNR2', group='Phase coded (second trip)', label='SNR, second trip',
         default_name='SNR2', dual_pol_required=False, default_checked=False, coded=True),
    dict(key='trip', moment='TRIP', group='Phase coded (second trip)', label='Stronger trip (1 or 2)',
         default_name='TRIP', dual_pol_required=False, default_checked=False, coded=True),

    dict(key='zdr', moment='ZDR', group='Polarimetric', label='Differential Reflectivity (ZDR)',
         default_name='ZDR', dual_pol_required=True, default_checked=False),
    dict(key='phidp', moment='PHIDP', group='Polarimetric', label='Differential Phase (PHIDP)',
         default_name='PHIDP', dual_pol_required=True, default_checked=False),
    dict(key='rhohv', moment='RHOHV', group='Polarimetric', label='Correlation Coefficient (RHOHV)',
         default_name='RHOHV', dual_pol_required=True, default_checked=False),
]

_BY_KEY = {spec['key']: spec for spec in PRODUCT_SPECS}


def product_by_key(key):
    return _BY_KEY.get(key)


def _grouped():
    groups = []
    by_group = {}
    for spec in PRODUCT_SPECS:
        g = spec['group']
        if g not in by_group:
            by_group[g] = []
            groups.append((g, by_group[g]))
        by_group[g].append(spec)
    return groups


# [(group_label, [spec, ...]), ...] in declaration order — what the dialog
# actually iterates over to build its checkbox/name-entry rows.
PRODUCT_GROUPS = _grouped()
