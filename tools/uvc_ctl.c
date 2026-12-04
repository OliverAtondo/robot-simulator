// Read / write UVC camera controls (focus, exposure, white balance) on macOS via IOKit.
// No libraries to install: build with
//   clang -O2 -framework IOKit -framework CoreFoundation tools/uvc_ctl.c -o tools/uvc_ctl
// Usage:
//   uvc_ctl <vendor_id> <product_id> get <unit> <selector> <len> [GET_CUR|GET_MIN|GET_MAX|GET_DEF|GET_RES]
//   uvc_ctl <vendor_id> <product_id> set <unit> <selector> <len> <value>
// ids in decimal or 0x hex. Prints the value (little-endian, signed for len 2). Interface 0 = VideoControl.
// Python wrapper with named controls: arm_ai/vision/uvc.py.

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/usb/IOUSBLib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static IOUSBDeviceInterface **open_device(int vid, int pid) {
    CFMutableDictionaryRef match = IOServiceMatching(kIOUSBDeviceClassName);
    CFNumberRef v = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &vid);
    CFNumberRef p = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &pid);
    CFDictionarySetValue(match, CFSTR(kUSBVendorID), v);
    CFDictionarySetValue(match, CFSTR(kUSBProductID), p);
    CFRelease(v);
    CFRelease(p);
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, match);
    if (!service) return NULL;
    IOCFPlugInInterface **plugin = NULL;
    SInt32 score = 0;
    kern_return_t kr = IOCreatePlugInInterfaceForService(service, kIOUSBDeviceUserClientTypeID,
                                                         kIOCFPlugInInterfaceID, &plugin, &score);
    IOObjectRelease(service);
    if (kr != KERN_SUCCESS || !plugin) return NULL;
    IOUSBDeviceInterface **dev = NULL;
    (*plugin)->QueryInterface(plugin, CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID), (LPVOID *)&dev);
    (*plugin)->Release(plugin);
    return dev;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s vid pid get|set unit selector len [request|value]\n", argv[0]);
        return 2;
    }
    int vid = (int)strtol(argv[1], NULL, 0), pid = (int)strtol(argv[2], NULL, 0);
    int is_set = strcmp(argv[3], "set") == 0;
    int unit = (int)strtol(argv[4], NULL, 0), sel = (int)strtol(argv[5], NULL, 0);
    int len = (int)strtol(argv[6], NULL, 0);
    if (len < 1 || len > 4) { fprintf(stderr, "len must be 1-4\n"); return 2; }
    UInt8 req_code = 0x81;                         // GET_CUR
    if (!is_set && argc > 7) {
        if (!strcmp(argv[7], "GET_MIN")) req_code = 0x82;
        else if (!strcmp(argv[7], "GET_MAX")) req_code = 0x83;
        else if (!strcmp(argv[7], "GET_RES")) req_code = 0x84;
        else if (!strcmp(argv[7], "GET_DEF")) req_code = 0x87;
    }
    IOUSBDeviceInterface **dev = open_device(vid, pid);
    if (!dev) { fprintf(stderr, "camera %04x:%04x not found\n", vid, pid); return 1; }
    UInt8 buf[4] = {0, 0, 0, 0};
    IOUSBDevRequest r;
    r.bmRequestType = is_set ? USBmakebmRequestType(kUSBOut, kUSBClass, kUSBInterface)
                             : USBmakebmRequestType(kUSBIn, kUSBClass, kUSBInterface);
    r.bRequest = is_set ? 0x01 : req_code;         // SET_CUR / GET_*
    r.wValue = (UInt16)(sel << 8);
    r.wIndex = (UInt16)(unit << 8);                // interface 0 (VideoControl)
    r.wLength = (UInt16)len;
    r.pData = buf;
    if (is_set) {
        if (argc < 8) { fprintf(stderr, "set needs a value\n"); return 2; }
        long val = strtol(argv[7], NULL, 0);
        for (int i = 0; i < len; i++) buf[i] = (UInt8)((val >> (8 * i)) & 0xff);
    }
    IOReturn kr = (*dev)->DeviceRequest(dev, &r);
    (*dev)->Release(dev);
    if (kr != kIOReturnSuccess) { fprintf(stderr, "request failed: 0x%08x\n", kr); return 1; }
    if (!is_set) {
        long val = 0;
        for (int i = 0; i < len; i++) val |= ((long)buf[i]) << (8 * i);
        if (len == 2 && (val & 0x8000)) val -= 0x10000;
        printf("%ld\n", val);
    }
    return 0;
}
