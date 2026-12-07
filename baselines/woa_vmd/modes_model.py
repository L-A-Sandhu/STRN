from tensorflow import keras
def build(seed=77):
 keras.utils.set_random_seed(seed)
 inp=keras.Input((96,5),name='past_residual_modes');predictions=[]
 for k in range(5):
  h=keras.layers.LSTM(80,activation='relu',recurrent_activation='sigmoid',
   return_sequences=False,name=f'mode_{k+1}_lstm')(inp[:,:,k:k+1])
  predictions.append(keras.layers.Reshape((12,1),name=f'mode_{k+1}_reshape')(keras.layers.Dense(12,name=f'mode_{k+1}_forecast')(h)))
 return keras.Model(inp,keras.layers.Concatenate(axis=-1,name='direct_twelve_modes')(predictions),name='paper_VMD_LSTM')
