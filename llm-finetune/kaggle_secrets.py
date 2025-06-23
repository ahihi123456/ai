class UserSecretsClient:
   def __init__(self):
      self.keys = {
         'hf_read': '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',
         'hf_write': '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',
      }
   def get_secret(self, name):
      return self.keys[name]
