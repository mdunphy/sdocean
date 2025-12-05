from pyproj import Proj, Transformer

def ll2xy(lon,lat):
    # LCC is reasonable for the area we're considering
    proj = Proj(proj='lcc', lat_1=47, lat_2=51, lat_0=49, lon_0=-133)
    x, y = proj(lon, lat)  # project to x,y in meters
    return x,y

def trim_nearshore(x,y):
    x1,y1 = 400e3,100e3
    x2,y2 = 600e3,-75e3
    m = (y2-y1)/(x2-x1)
    b = y1-m*x1
    mask = y > (m*x + b)
    return ~mask

