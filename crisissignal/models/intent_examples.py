"""Fictional contrasts to supplement US archive labels. No storm names."""
import itertools

LABELS=('Request','Offer','Discussion')
PATTERNS=[
    ('We need {} right now.', 'We can provide {} right now.', 'The mayor spoke about {} today.'),
    ('Can anyone bring us {}?', 'I can bring you {}.', 'Someone brought them {} yesterday.'),
    ('Please send {} to the shelter.', 'We are giving out {} at the shelter.', 'The shelter stopped handing out {}.'),
    ('Is there anywhere I can get {}?', 'I have extra {} if anyone needs it.', 'I read a story about {}.'),
    ('Please help my neighbors find {}.', 'Contact me if you need {}.', 'How does the county pay for {}?'),
    ('People here urgently need {}.', 'Come by our center for free {}.', 'Thanks for delivering {} last night.'),
    ('My family ran out of {} and needs help.', 'Our volunteers have {} ready for pickup.', 'Volunteers collected {} last month.'),
    ('Where can we find {} tonight?', 'We have {} available tonight.', 'News update on {} tonight.'),
    ('We are requesting {} for stranded families.', 'We can deliver {} to stranded families.', 'The paper covered the delivery of {}.'),
    ('Still waiting for {}. Please help!', 'I can spare {}. Message me!', 'I wish I could send {}.'),
    ('The clinic needs {} immediately.', 'Our clinic is supplying {} for free.', 'The clinic received {}.'),
    ('Our block has no {}. We need help.', 'Let me know who needs {}. I can deliver.', 'They said {} was delivered.'),
]
RESOURCES=['drinking water','a ride','medical supplies','food','diapers','a generator','blankets','a safe place to stay']
OTHER=[
    ('I am trapped in my apartment, please send a rescue boat.','I have a boat and can pick up stranded families.','The rescue boat reached the apartment this morning.'),
    ('Please get us out of here.', 'We can evacuate people. Call us.', 'Officials are discussing evacuation plans.'),
    ('Can someone help locate my brother?', 'I can help you search for your family.', 'They found his brother safe.'),
    ('I cannot reach my family, can anyone check on them?', 'I can check on your relatives in the area.', 'Thinking of everyone missing family.'),
    ('Need a volunteer driver at the shelter.', 'I can volunteer as a driver.', 'Please donate to the relief fund.'),
    ('A neighbor is stranded upstairs and needs rescue.', 'We have space for two families tonight.', 'Praying for everyone affected.'),
    ('Our rescue team needs more boats now.', 'Our team is offering free transport.', 'Here are ways to donate to the rescue team.'),
    ('Anyone know an open shelter near us?', 'Our doors are open to anyone displaced.', 'They no longer need help.'),
]
# Reserved checks use different wording and resources. Never passed to fit.
CHECKS=[
    ('My dad is stuck on the second floor. Could somebody pick him up?', 'I have two seats in my truck for anyone stuck downtown.', 'A truck picked up the last two passengers.'),
    ('Our infant is out of formula, where could we get some?', 'Baby formula is free at our pharmacy while stocks last.', 'The pharmacy reported a shortage of formula yesterday.'),
    ('Anyone able to lend a wheelchair to a shelter resident?', 'There is a spare wheelchair here you are welcome to borrow.', 'Wheelchair access was discussed at the meeting.'),
    ('Who can take me and my pets to safety?', 'Room in my van for pets and their owners.', 'Animal evacuation was on the evening news.'),
    ('Send a medic to the school, a man has collapsed.', 'I am a medic available to assist at the school.', 'The medic who helped at the school was honored.'),
    ('Could you check whether my aunt is safe?', 'Happy to check on loved ones near my street, DM me.', 'My aunt just confirmed she is safe.'),
    ('Desperate for fuel to run the pump. Can you help?', 'Bring a can to my garage for free fuel.', 'Fuel prices keep climbing.'),
    ('We have nowhere to sleep after the fire.', 'Anyone displaced can stay in my guest room.', 'I wish everyone affected a safe night.'),
    ('Who has insulin for a person stranded downtown?', 'Our mobile team can drop off insulin today.', 'The city announced an insulin delivery yesterday.'),
    ('The community kitchen is short of cooks. Please come help.', 'I am ready to cook for displaced families.', 'Volunteers cooked hundreds of meals.'),
]


def examples(check=False):
    triples=CHECKS if check else OTHER+[tuple(t.format(resource) for t in group)
                                        for group,resource in itertools.product(PATTERNS,RESOURCES)]
    return [(text,k) for triple in triples for k,text in enumerate(triple)]
