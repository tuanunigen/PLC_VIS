"""Some functions commonly used in the samples."""

import DmvSDK


def print_image_info(image):
    """Prints image information

    Args:
        image (DcImage): The target image
    """
    print(f"  width: {DmvSDK.DcImageGetWidth(image)}", end="")
    print(f"  height: {DmvSDK.DcImageGetHeight(image)}", end="")

    print("  pixel format: ", end="")
    print(DmvSDK.DcPixelFormatToString(DmvSDK.DcImageGetPixelFormat(image)),
          end="")

    print(f"  data_size: {DmvSDK.DcImageGetDataSize(image)}", end="")
    byte_array = DmvSDK.DcImageGetData(image)
    print(f"  first byte: {byte_array[0]}")
