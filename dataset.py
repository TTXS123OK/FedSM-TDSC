class Dataset(object):
    def __init__(self, name):
        self.train = {}
        self.val = {}
        self.test = {}
        self.user_cnt = 0

        # Load training data
        with open(f'data/{name}/train.txt', 'r') as f:
            for line in f.readlines():
                raw = list(map(int, line.rstrip().split()))
                assert self.user_cnt == raw[0]
                self.train[raw[0]] = raw[1:]
                self.user_cnt += 1

        # Verify user count and load validation data
        user_cnt = 0
        with open(f'data/{name}/val.txt', 'r') as f:
            for line in f.readlines():
                raw = list(map(int, line.rstrip().split()))
                assert user_cnt == raw[0]
                self.val[raw[0]] = raw[1:]
                user_cnt += 1
        assert user_cnt == self.user_cnt

        # Load test data
        user_cnt = 0
        with open(f'data/{name}/test.txt', 'r') as f:
            for line in f.readlines():
                raw = list(map(int, line.rstrip().split()))
                assert user_cnt == raw[0]
                self.test[raw[0]] = raw[1:]
                user_cnt += 1
        assert user_cnt == self.user_cnt

        # Calculate sizes
        # self.train_size = sum([len(self.train[i]) for i in self.train])
        # self.val_size = sum([len(self.val[i]) for i in self.val])
        # self.test_size = sum([len(self.test[i]) for i in self.test])

        # print(f"Dataset loaded: {name}")
        # print(f"Users: {self.user_cnt}")
        # print(f"Train size: {self.train_size}")
        # print(f"Validation size: {self.val_size}")
        # print(f"Test size: {self.test_size}")
