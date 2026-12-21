from tensorflow.keras.layers import Conv2D , BatchNormalization, MaxPool2D, Activation
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import Conv2DTranspose, Concatenate, Input

def conv_blocks(inputs, num_filters):
    x = Conv2D(num_filters, 2, padding ="same")(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(num_filters, 2, padding ="same")(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    return x 

def ecncoder_block(inputs, num_filters):
    x = conv_blocks(inputs, num_filters)
    p = MaxPool2D((2,2))(x)
    return x,p

def decoder_block(inputs, skip_features, num_filters):
    x = Conv2DTranspose(num_filters, (2,2), strides=2, padding="same")(inputs)
    x = Concatenate()([x,skip_features])
    return x 

def build_unet(input_shape):
    inputs = Input(input_shape)


    s1, p1 = ecncoder_block(inputs, 64)
    s2, p2 = ecncoder_block(p1, 128)
    s3, p3 = ecncoder_block(p2, 256)
    s4, p4 = ecncoder_block(p3, 512)

    b1 = conv_blocks(p4, 1024)

    d1 = decoder_block(b1, s4, 512)
    d2 = decoder_block(d1, s3, 256)
    d3 = decoder_block(d2, s2, 128)
    d4 = decoder_block(d3, s1, 64)


    outputs = Conv2D(1,1 , padding="same", activation="sigmoid")(d4)

    model = Model(inputs , outputs, name="UNET")
    return model 

if __name__ == "__main__":
    input_shape = (512, 512, 3)
    model = build_unet(input_shape)
    model.summary()