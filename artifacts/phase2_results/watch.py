import pynvml as n
import time,csv,sys
n.nvmlInit()
h=n.nvmlDeviceGetHandleByIndex(0)
with open(sys.argv[1],'w',buffering=1) as f:
    w=csv.writer(f)
    w.writerow(['time','busy','memory_busy','watts','vram_mib','sm_mhz','temperature','joules'])
    while True:
        t=time.monotonic()
        u=n.nvmlDeviceGetUtilizationRates(h)
        w.writerow([t,u.gpu,u.memory,n.nvmlDeviceGetPowerUsage(h)/1000,n.nvmlDeviceGetMemoryInfo(h).used/2**20,n.nvmlDeviceGetClockInfo(h,n.NVML_CLOCK_SM),n.nvmlDeviceGetTemperature(h,n.NVML_TEMPERATURE_GPU),n.nvmlDeviceGetTotalEnergyConsumption(h)/1000])
        time.sleep(max(0,.2-(time.monotonic()-t)))

