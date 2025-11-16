import comin
from mpi4py import MPI
import numpy as np
import sys
from tools.cell_search import *
from tools.extend_mask import *
from tools.polygon import *
from tools.utils import *
from tools.vertical_interpolation import *
from tools.write_output_zarr import *
# from tools.yacsmoother.py import *

# Initialization
host_comm = MPI.Comm.f2py(comin.parallel_get_host_mpi_comm())
rank = host_comm.Get_rank()
size = host_comm.Get_size()

#parameters
domain_id = 1
pres_threshold = 10100  # Pa
start_height = 5000
stop_height = 9000
interval_height = 5

domain = comin.descrdata_get_domain(domain_id)
nlev = domain.nlev
ncells = domain.cells.ncells

pres_msl_descriptor = ("pres_msl", domain_id)
pres_descriptor = ("pres", domain_id)
geopot_descriptor = ("geopot", domain_id)
temp_descriptor = ("temp", domain_id)
sp_10m_descriptor = ("sp_10m", domain_id)

clat = np.ravel(domain.cells.clat)[:ncells]
clon = np.ravel(domain.cells.clon)[:ncells]

w_ffield = EventWriter("PT30S", "ffield.zarr")
w_ffield.register_output_field("pres_msl")
w_ffield.register_output_field("temp")
w_ffield.register_output_field("sp_10m")
w_ffield.initialize_output()

w_pres_msl_mlo = EventWriter("PT30S", "pres_msl_mlo.zarr")
w_pres_msl_mlo.register_output_field("pres_msl_mlo")
w_pres_msl_mlo.initialize_output()

w_temp_mhi = EventWriter("PT30S", "temp_mhi.zarr")
w_temp_mhi.register_output_field("temp_mhi")
w_temp_mhi.initialize_output()

z_ifc_descriptor = ("z_ifc", domain_id)


@comin.EP_SECONDARY_CONSTRUCTOR
def sec_ctr():
    # comin which variables you want to access.
    global pres_msl, pres, geopot, temp, sp_10m, z_ifc
    pres_msl = comin.var_get([comin.EP_ATM_WRITE_OUTPUT_AFTER],
                             pres_msl_descriptor,
                             flag=comin.COMIN_FLAG_READ)
    
    pres = comin.var_get([comin.EP_ATM_WRITE_OUTPUT_AFTER],
                         pres_descriptor,
                         flag=comin.COMIN_FLAG_READ)
    geopot = comin.var_get([comin.EP_ATM_WRITE_OUTPUT_AFTER],
                           geopot_descriptor,
                           flag=comin.COMIN_FLAG_READ)
    temp = comin.var_get([comin.EP_ATM_WRITE_OUTPUT_AFTER],
                         temp_descriptor,
                         flag=comin.COMIN_FLAG_READ)
    sp_10m = comin.var_get([comin.EP_ATM_WRITE_OUTPUT_AFTER],
                           sp_10m_descriptor,
                           flag=comin.COMIN_FLAG_READ)

    
    z_ifc = comin.var_get([comin.EP_ATM_WRITE_OUTPUT_AFTER],
                   z_ifc_descriptor,
                   flag=comin.COMIN_FLAG_READ)
    

def detect_pressure():
    pres_msl_np = np.asarray(pres_msl).flatten(order="F")[:ncells]
    pres_np = np.asarray(pres)
    geopot_np = np.asarray(geopot)
    temp_np = np.asarray(temp)
    sp_10m_np = np.asarray(sp_10m)

    # Levels 17-25
    max_temp = np.max(temp_np[:,25:33,:], axis=1)

    # Parameters
    num_minima = 10
    radius_km = 200  # change as needed
    earth_radius_km = 6371.0
    
    # Convert lat/lon to degrees for distance calculation
    clat_deg = np.rad2deg(clat)
    clon_deg = np.rad2deg(clon)
    
    masked_pres = pres_msl_np.copy()
    excluded_mask = np.zeros_like(pres_msl_np, dtype=bool)
    global_min_indices = []

    # Create masks for zarr
    pres_mask = pres_msl_np < 101000.0
    temp_mask = max_temp > 293.15
    true_mask = np.full_like(pres_np, True, dtype=bool, order="F")

    # Flatten masks for zarr
    pres_mask = pres_mask.flatten(order="F")[:ncells]
    temp_mask = temp_mask.flatten(order="F")[:ncells]
    true_mask = true_mask.flatten(order="F")[:ncells]

    # Write zarr outputs
    if (w_ffield.is_time_to_write()):
        w_pres_msl_mlo.write(pres_mask, pres_msl_mlo=pres_msl_np)
        w_temp_mhi.write(temp_mask, temp_mhi=max_temp)
        w_ffield.write(true_mask, pres_msl=pres_msl_np, temp=max_temp, sp_10m=sp_10m_np)
    
    for i in range(num_minima):
        # Mask previously excluded points
        masked_pres[excluded_mask] = np.inf
    
        # Local min
        local_min_idx = np.argmin(masked_pres)
        local_min_val = masked_pres[local_min_idx]
    
        # Global min
        global_min_val = host_comm.allreduce(local_min_val, op= MPI.MIN)
    
        if local_min_val == global_min_val:
            lat_min = clat_deg[local_min_idx]
            lon_min = clon_deg[local_min_idx]
            global_min_indices.append(local_min_idx)

            if i == num_minima - 1:
                for idx in global_min_indices:
                    lat = clat_deg[idx]
                    lon = clon_deg[idx]
                    print(f"Index {idx} Pres {pres_msl_np[idx]} Lat {lat} Lon {lon}", file=sys.stderr)

            # Interpolation (optional)
            pres_300 = plev_interpolation(geopot_np, pres_np, 30000, ncells)
            pres_500 = plev_interpolation(geopot_np, pres_np, 50000, ncells)
            pres_300 = np.reshape(pres_300, (-1,), order="F")[:ncells]
            pres_500 = np.reshape(pres_500, (-1,), order="F")[:ncells]

            print(f"[{i}] MSL min: {local_min_val} at {lat_min:.2f}, {lon_min:.2f}", file=sys.stderr)
            print(f"[{i}] geopot(300hPa) = {pres_300[local_min_idx]} ", end="", file=sys.stderr)
            print(f"geopot(500hPa) = {pres_500[local_min_idx]} ", file=sys.stderr)

        # Broadcast min lat/lon to all
        # Determine root rank
        root_rank = -1
        if local_min_val == global_min_val:
            root_rank = rank
        root_rank = host_comm.allreduce(root_rank, op=MPI.MAX)

        # Broadcast the coordinates from the root
        min_coords = host_comm.bcast((lat_min, lon_min) if rank == root_rank else None, root=root_rank)


        # Compute distance to the found minimum
        dlat = np.radians(clat_deg - min_coords[0])
        dlon = np.radians(clon_deg - min_coords[1])
        a = np.sin(dlat / 2.0)**2 + np.cos(np.radians(min_coords[0])) * np.cos(np.radians(clat_deg)) * np.sin(dlon / 2.0)**2
        c = 2 * np.arcsin(np.sqrt(a))
        dist_km = earth_radius_km * c

        # Mask all points within the radius
        excluded_mask |= dist_km < radius_km

    #detect_temp(pres_msl_np)
    

    # global_min_indices now contains local indices (on rank where min occurred)




def detect_temp(pressure_indexes):
    (indices, height_levels) = (-1, -1)
    if (rank==0):
        (indices, height_levels)= get_nlevel()
    (indices, height_levels) = host_comm.bcast((indices, height_levels), root=0)
    #print("Found indexes:", indices, file=sys.stderr)          # es. [30, 25, 21, 17, 14]
    #print("corrispondent values:", height_levels[indices], file=sys.stderr)
    temp_np = np.asarray(temp).squeeze()
    

    res = max_in_band(temp_np, height_levels, start_height, stop_height)
    #print("Shape:", res.shape, file=sys.stderr)           # (32, 36)
    temp_np2 = res.flatten(order="F")[:ncells]
    max_temp_idx = np.argmax(temp_np2)
    max_temp = temp_np2[max_temp_idx]


    glb_max_temp = np.empty(1)
    host_comm.Allreduce(np.float64(max_temp), glb_max_temp.data, op=MPI.MAX)
    glb_max_temp = glb_max_temp[0]
    lat = np.rad2deg(clat[max_temp_idx])
    lon = np.rad2deg(clon[max_temp_idx])

    if (rank == 0):
        print("max_temp", glb_max_temp, file=sys.stderr)
        print(f"Maximum MSL pressure: {glb_max_temp} at {lat}, {lon}", file=sys.stderr)



@comin.EP_ATM_WRITE_OUTPUT_AFTER
def detect():
    detect_pressure()





#---------helpers------

def get_nlevel():
    z_np = np.asarray(z_ifc).squeeze()
    print(z_np.shape, file=sys.stderr)
    height_levels = z_np[0, :, 0]
    print(height_levels.shape, file=sys.stderr)
    #print_with_index(height_levels)
    indices = closest_indices(height_levels, start_height, stop_height, interval_height)
    return (indices, height_levels)




def max_in_band(arr3d, height_levels, h_low, h_high):

    lo, hi = sorted((h_low, h_high))
    mask = (height_levels >= lo) & (height_levels <= hi)
    idx  = np.where(mask)[0]
    #print("idx: ", idx, file=sys.stderr)

    if idx.size == 0:
        raise ValueError("No levels in the interval")

    sub = arr3d[:, idx.min():idx.max()+1, :]
    #print("sub_shape", sub.shape, file=sys.stderr)
    return np.max(sub, axis=1)


def print_with_index(vec, precision=4):
    for i, v in enumerate(vec):
        print(f"{i:2d}: {v:.{precision}f}", file=sys.stderr)

def closest_indices(vec, start, stop, n):

    targets = np.linspace(start, stop, n)
    idx = [int(np.abs(vec - t).argmin()) for t in targets]

    return idx




