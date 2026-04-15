def clear_files_in_the_list(list_of_paths):#该函数按list_of_paths列表中记录的文件地址依次创建文件
    for file_name in list_of_paths:
        open(file_name, 'w').close() #open()中指定w：创建新文本文件，如果文件已存在，源文件内容全部消失！

def add_text_to_file(text, file_path):#将text内容以追加模式写入到file_path所指定的文件中
    with open(file_path, 'a') as f: #a，追加写入文本模式。追加的模式，就是在文件的末尾写入，不破坏文件原来的内容。
        f.write(text)