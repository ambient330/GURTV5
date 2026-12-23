"""CFRadial reader: datetime parsing and a small synthetic file read."""
import os, sys, tempfile
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..")]
import numpy as np
from datetime import datetime
from readers.cfradial_reader import _parse_datetime, read_cfradial

def test_parse():
    assert _parse_datetime("2024-05-24T00:31:20Z") == datetime(2024, 5, 24, 0, 31, 20)
    assert _parse_datetime("2024-05-24T00:31:20 -05:00") == datetime(2024, 5, 24, 5, 31, 20)
    assert _parse_datetime("2024-05-24T00:31:20+0530") == datetime(2024, 5, 23, 19, 1, 20)
    assert _parse_datetime("2000-01-01 12:00") == datetime(2000, 1, 1, 12, 0)   # not mistaken for an offset
    assert _parse_datetime("nope") is None

class _Vol:
    def __init__(self): self.sweeps = []
class _Sw:
    def __init__(self): self.fields = {}

def test_read():
    import netCDF4
    path = os.path.join(tempfile.mkdtemp(), "t.nc")
    nc = netCDF4.Dataset(path, "w")
    nc.createDimension("time", 6); nc.createDimension("range", 4); nc.createDimension("sweep", 2)
    nc.instrument_name = "TEST"
    t = nc.createVariable("time", "f8", ("time",)); t.units = "seconds since 2024-05-24T00:31:20Z"; t[:] = [0, 1, 2, 10, 11, 12]
    nc.createVariable("azimuth", "f4", ("time",))[:] = np.arange(6)
    nc.createVariable("elevation", "f4", ("time",))[:] = 1.0
    nc.createVariable("range", "f4", ("range",))[:] = [100, 200, 300, 400]
    nc.createVariable("sweep_start_ray_index", "i4", ("sweep",))[:] = [0, 3]
    nc.createVariable("sweep_end_ray_index", "i4", ("sweep",))[:] = [2, 5]
    nc.createVariable("fixed_angle", "f4", ("sweep",))[:] = [1.0, 2.0]
    for nm, val in (("latitude", 35.0), ("longitude", -97.0), ("altitude", 300.0)):
        nc.createVariable(nm, "f8", ())[:] = val
    v = nc.createVariable("VE", "f4", ("time", "range"), fill_value=-9999.0)
    d = np.ma.masked_array(np.ones((6, 4), "f4"), mask=np.zeros((6, 4), bool)); d.mask[0, 0] = True
    v[:] = d
    nc.close()
    vol = read_cfradial(path, RadarVolume=_Vol, SweepData=_Sw)
    assert len(vol.sweeps) == 2 and vol.radar_name == "TEST" and vol.field_names == ["VE"]
    assert vol.sweeps[1].scan_time == datetime(2024, 5, 24, 0, 31, 30)
    f = vol.sweeps[0].fields["VE"]
    assert f.shape == (3, 4) and f.mask[0, 0] and not f.mask[1, 1]

def test_read_range_per_ray():
    """DOW files store 'range' per ray, (time, range), when the gate spacing changes between sweeps."""
    import netCDF4
    path = os.path.join(tempfile.mkdtemp(), "r2.nc")
    nc = netCDF4.Dataset(path, "w")
    nc.createDimension("time", 6); nc.createDimension("range", 4); nc.createDimension("sweep", 2)
    t = nc.createVariable("time", "f8", ("time",)); t.units = "seconds since 2024-05-24T00:31:20Z"; t[:] = [0, 1, 2, 10, 11, 12]
    nc.createVariable("azimuth", "f4", ("time",))[:] = np.arange(6)
    nc.createVariable("elevation", "f4", ("time",))[:] = 1.0
    rg = np.zeros((6, 4), "f4"); rg[:3] = [0, 37, 74, 111]; rg[3:] = [0, 75, 150, 225]
    nc.createVariable("range", "f4", ("time", "range"))[:] = rg
    nc.createVariable("sweep_start_ray_index", "i4", ("sweep",))[:] = [0, 3]
    nc.createVariable("sweep_end_ray_index", "i4", ("sweep",))[:] = [2, 5]
    nc.createVariable("fixed_angle", "f4", ("sweep",))[:] = [1.0, 2.0]
    for nm, val in (("latitude", 35.0), ("longitude", -97.0), ("altitude", 300.0)):
        nc.createVariable(nm, "f8", ())[:] = val
    nc.createVariable("VE", "f4", ("time", "range"), fill_value=-9999.0)[:] = np.ones((6, 4), "f4")
    nc.close()
    vol = read_cfradial(path, RadarVolume=_Vol, SweepData=_Sw)
    assert vol.field_names == ["VE"], vol.field_names                      # the range table is not a data field
    assert len(vol.sweeps) == 2 and vol.sweeps[0].fields["VE"].shape == (3, 4)
    assert np.allclose(vol.sweeps[0].ranges, [0, 37, 74, 111]) and np.allclose(vol.sweeps[1].ranges, [0, 75, 150, 225])
    assert not getattr(vol.sweeps[0], "ranges_vary_within_sweep", False)

if __name__ == "__main__":
    test_parse(); test_read(); test_read_range_per_ray(); print("ALL PASSED")
