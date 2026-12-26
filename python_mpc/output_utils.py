import os


def move_generated_files(output_dir, file_names):
    if output_dir is None:
        return

    os.makedirs(output_dir, exist_ok=True)
    pending = list(file_names)
    while pending:
        file_name = pending.pop()
        if isinstance(file_name, (list, tuple)):
            pending.extend(file_name)
            continue

        output_file_name = os.path.join(
            output_dir, os.path.basename(file_name))
        if os.path.abspath(file_name) == os.path.abspath(output_file_name):
            continue
        if os.path.isfile(file_name):
            os.replace(file_name, output_file_name)
        elif not os.path.isfile(output_file_name):
            raise FileNotFoundError(file_name)
