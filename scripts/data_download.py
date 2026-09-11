import requests

# URL link 
url = "https://www.openml.org/data/download/31/dataset_31_credit-g.arff"
filename = "raw_dataset.arff"

response = requests.get(url, allow_redirects=True)

if response.status_code == 200:
    with open(filename, 'wb') as f:
        f.write(response.content)
    print(f"File '{filename}' downloaded successfully!")

    # TODO - relocate file to ~/data/raw
else:
    print(f"Download failed with status code: {response.status_code}")

