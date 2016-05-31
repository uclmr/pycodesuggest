import os
from glob import iglob
import hashlib

train_proportion = 0.5
valid_proportion = 0.2

path = "/Volumes/SAMSUNG/pythonRepos"
#path = "/Users/avishkar/pythonRepos"
subdirectories = [os.path.join(path,o) for o in os.listdir(path) if os.path.isdir(os.path.join(path,o))]

python_files = [(directory, [y for x in os.walk(directory) for y in iglob(os.path.join(x[0], '*.py'))])
                for directory in subdirectories]


def split_files():
    train_files = []
    valid_files = []
    test_files = []

    train_split = int(len(python_files) * train_proportion)
    valid_split = train_split + int(len(python_files) * valid_proportion)
    for project in python_files[:train_split]:
        train_files.extend(project[1])

    for project in python_files[train_split:valid_split]:
        valid_files.extend(project[1])

    for project in python_files[valid_split:]:
        test_files.extend(project[1])

    def write_to_file(fname, lst):
        with open(os.path.join(path, fname), "w") as write_file:
            for f in lst:
                print(f, file=write_file)

    write_to_file("train_files.txt", train_files)
    write_to_file("valid_files.txt", valid_files)
    write_to_file("test_files.txt", test_files)


def check_duplicates():
    def hashfile(path, blocksize=65536):
        afile = open(path, 'rb')
        hasher = hashlib.md5()
        buf = afile.read(blocksize)
        while len(buf) > 0:
            hasher.update(buf)
            buf = afile.read(blocksize)
        afile.close()
        return hasher.hexdigest()

    dups = {}
    for filename in python_files:
        file_hash = hashfile(filename)
        if file_hash in dups:
            dups[file_hash].append(path)
        else:
            dups[file_hash] = [path]

    results = list(filter(lambda x: len(x) > 1, dups.values()))
    if len(results) > 0:
        print('Duplicate candidates Found:')
        for result in results:
            for subresult in result:
                print('\t\t%s' % subresult)
            print('___________________')

    else:
        print('No duplicate files found.')

if __name__ == "__main__":
    split_files()





