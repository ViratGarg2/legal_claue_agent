import csv

INPUT_FILE = "./legal_docs.csv"

def get_number_of_categories(file_path):
    with open(file_path) as file:
        reader = csv.reader(file)
        cat = set()
        next(reader)
        len_tot = 0
        # i = 0
        for r in reader:
            cat.add(r[2])
            len_tot += len(r[1])
    len_avg = len_tot/reader.line_num
    return len(cat),len_avg

if __name__ == "__main__":
    num_categories, avg_length = get_number_of_categories(INPUT_FILE)
    print(f"Number of unique categories in the legal documents: {num_categories}")
    print(f"Average length of the legal documents: {avg_length}")