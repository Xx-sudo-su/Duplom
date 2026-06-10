import subprocess

def get_stats():

    result = subprocess.check_output(
        ["tegrastats"],
        stderr=subprocess.STDOUT
    )

    return result.decode()

print(get_stats())