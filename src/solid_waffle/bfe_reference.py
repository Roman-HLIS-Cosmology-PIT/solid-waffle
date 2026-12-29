'''
Functions to create BFE reference file for bfe_correction.py

'''
import asdf
import ast
import numpy as np
import sys
from solid_waffle import ftsolve
from datetime import datetime as dt

def extract_summary_column(filename, col):
     with open(filename) as f:
             data = np.loadtxt(f)
     
             if data.ndim == 1:
                 data = data.reshape(1, -1)
             
             return data[:, col]

def deconv(filename, N, bfek):

    aD = extract_summary_column(filename, 11)
    aH = extract_summary_column(filename, 7)
    aV = extract_summary_column(filename, 8)

    a = []
    for i in range(len(bfek)):
        k = ftsolve.decenter(ftsolve.pad_to_N(np.array([[aD[i], aV[i], aD[i]], [aH[i], 1 - 4 * aD[i] - 2 * aV[i] - 2 * aH[i], aH[i]], [aD[i], aV[i], aD[i]]]), N))

        # solve Fourier version for asq: F(BFEK) = Ksq^2*asq + Ksq*Knl_sq
        b = ftsolve.decenter(ftsolve.pad_to_N(bfek[i], N))
        ksq = ftsolve.fft2(k)
        asq = (ftsolve.fft2(b)) / ksq**2
        a.append(ftsolve.ifft2(asq))
    return np.array(a)

def make_kernel(filename):
    columns = [extract_summary_column(filename, col) for col in range(14, 39)]

    data = np.array(columns)
    data = data.T
    bfek = data.reshape(1024, 5, 5) 

    a = deconv(filename, 5, bfek)
    kernel = np.nanmedian(a, axis=0)
    return kernel


def get_comments(filename):
    tree = {
        "creation_time": None,
        "software": {"name": None, "version": None},
        "detector": None,
        "input_files": {"light": [], "dark": []},
        "input_format": None,
        "time_slices": [],
        "mask": None,
    }

    current_file_list = None
    with open(filename, "r") as f:
        for raw_line in f:
            if not raw_line.startswith("#"):
                break

            line = raw_line[1:].strip()

            if line.startswith("This summary created at"):
                date_text = line.replace("This summary created at", "").strip()
                date_text = " ".join(date_text.split())
                # Format codes: %a=Sun %b=Oct %d=4 %H:%M:%S=00:18:01 %Y=2026
                tree["creation_time"] = dt.strptime(
                    date_text, "%a %b %d %H:%M:%S %Y"
                )

            elif line.startswith("Uses "):
                name, version = line.replace("Uses ", "").split()
                tree["software"]["name"] = name
                tree["software"]["version"] = version.lstrip("v")

            elif line.startswith("Detector:"):
                tree["detector"] = line.split(":", 1)[1].strip()

            elif line == "Light:":
                current_file_list = "light"

            elif line == "Dark:":
                current_file_list = "dark"

            elif line.startswith("Input format"):
                current_file_list = None 
                tree["input_format"] = int(line.split()[-1])

            elif line.startswith("Time slices:"):
                numbers = line.split(":", 1)[1].split()
                tree["time_slices"] = [int(n) for n in numbers]

            elif line.startswith("Mask:"):
                mask_text = line.split(":", 1)[1].strip()
                tree["mask"] = list(ast.literal_eval(mask_text))
                break

            elif current_file_list and line.endswith(".fits"):
                tree["input_files"][current_file_list].append(line)
    return tree

def create_asdf(metadata, kernel, output_file):
     tree = {
          "metadata": metadata,
          "roman": {
            "data": {
                    "bfe_kernel": kernel
            }
          }
     }
     af = asdf.AsdfFile(tree)
     af.write_to(output_file)
     print("Bfe Kernel written to " + output_file)


def main(args):
    if len(args) < 3:
        print("Usage: python bfe_reference.py <input_file> <output_file> ")
        sys.exit(1)
    filename = args[1]
    out_file = args[2]
    metadata = get_comments(filename)
    kernel = make_kernel(filename)
    create_asdf(metadata, kernel, out_file)

if __name__ == "__main__":
    main(sys.argv)

