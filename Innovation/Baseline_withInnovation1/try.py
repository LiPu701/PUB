import argparse

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--input', type=int, required=True, help='Num')

def main():
    args = parser.parse_args()
    print(args.input)

if __name__ == '__main__':
    main()