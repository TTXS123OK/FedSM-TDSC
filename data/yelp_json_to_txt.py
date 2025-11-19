import json

users = []
strid_to_intid = {}
user_cnt = 0
# Load the json file
with open('yelp_academic_dataset_user.json', 'r') as file:
    for line in file:
        user = json.loads(line)

        if (len(user["friends"].split(', ')) >= 10):
            strid_to_intid[user["user_id"]] = user_cnt
            users.append(user)

            user_cnt += 1
            if user_cnt % 10000 == 0:
                print(f'reading the {user_cnt}th user')
                # print(user["user_id"])
                # print(user["friends"].split(', '))

print(f'Number of valid user: {user_cnt}')

write_cnt = 0
with open('friendship.txt', 'w') as file_out:
    for user in users:
        friend_list = []
        for friend in user["friends"].split(', '):
            friend_id = strid_to_intid.get(friend)
            if friend_id is not None:
                friend_list.append(friend_id)
        if len(friend_list) > 0:
            file_out.write(f'{strid_to_intid[user["user_id"]]},' + ' '.join(map(str, friend_list)) + '\n')
        else:
            file_out.write(f'{strid_to_intid[user["user_id"]]}''\n')

        write_cnt += 1
        if write_cnt % 10000 == 0:
            print(f'writing the {write_cnt}th user')
