# Each conv specifies output channels and kernel size. No padding.
MODELS = {
    'FCN': [('flat',), ('linear',100), ('relu',), ('linear',100), ('relu',),
            ('linear',50), ('relu',), ('linear',10)],
    'CNN': [('conv',6,5), ('relu',), ('pool',), ('conv',16,5), ('relu',),
            ('pool',), ('conv',32,3), ('relu',), ('flat',),
            ('linear',120), ('relu',), ('linear',10)]
}
