import os


def save_cpp_code(code_text, file_name_no_extension, output_dir):
    if output_dir is None:
        return

    os.makedirs(output_dir, exist_ok=True)
    file_name = os.path.join(
        output_dir,
        os.path.basename(file_name_no_extension) + ".hpp",
    )
    with open(file_name, "w", encoding="utf-8") as code_file:
        code_file.write(code_text)
